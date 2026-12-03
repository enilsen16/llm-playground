"""
Time and memory of one attention layer, dense vs MoBA, as context grows.

    python bench_attention.py                         # CUDA: dense SDPA vs compiled flex MoBA
    python bench_attention.py --lengths 1024,2048,4096 --device mps

GPT-2 small shapes (12 heads x 64). Reports forward+backward time, peak memory (CUDA),
and the share of causal (query tile, key block) pairs the flex kernel computes.
With --gating tile (default) MoBA uses the 'gather' path on every device, which does
only the sparse work. With --gating token, CUDA uses compiled flex and other devices
use the O(T^2) reference, which is for correctness, not speed.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from moba import moba_attention, resolve_impl, tile_density

p = argparse.ArgumentParser()
p.add_argument("--lengths", default="2048,4096,8192,16384,32768,65536")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
p.add_argument("--heads", type=int, default=12)
p.add_argument("--head_dim", type=int, default=64)
p.add_argument("--block_size", type=int, default=64)
p.add_argument("--topk", type=int, default=16)
p.add_argument("--gating", default="tile", choices=["token", "tile"])
p.add_argument("--iters", type=int, default=10)
p.add_argument("--forward_only", action="store_true")
p.add_argument("--dtype", default=None, choices=["float32", "bfloat16", "float16"])
args = p.parse_args()

dev = torch.device(args.device)
dtype = getattr(torch, args.dtype) if args.dtype else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
impl = resolve_impl("auto", dev, args.gating)
backward = not args.forward_only and (dev.type == "cuda" or impl != "flex")

dense = lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)
moba = lambda q, k, v: moba_attention(q, k, v, block_size=args.block_size, topk=args.topk, impl=impl, gating=args.gating)
if dev.type == "cuda":
    moba = torch.compile(moba)


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def run(fn, T):
    q, k, v = (torch.randn(1, args.heads, T, args.head_dim, device=dev, dtype=dtype, requires_grad=backward)
               for _ in range(3))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(2):  # warmup and compile
        y = fn(q, k, v)
        if backward:
            y.sum().backward()
    sync()
    t0 = time.perf_counter()
    for _ in range(args.iters):
        y = fn(q, k, v)
        if backward:
            y.sum().backward()
    sync()
    ms = (time.perf_counter() - t0) / args.iters * 1e3
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
    return ms, mem, (q, k)


print(f"device={dev} impl={impl} dtype={dtype} pass={'fwd+bwd' if backward else 'fwd'} "
      f"gating={args.gating} block={args.block_size} topk={args.topk} (reads <= {args.block_size * args.topk} tokens/query)")
print(f"{'T':>7} | {'dense ms':>9} {'GiB':>6} | {'moba ms':>9} {'GiB':>6} | {'speedup':>7} | {'tiles run':>9}")
for T in map(int, args.lengths.split(",")):
    row = [f"{T:>7}"]
    try:
        d_ms, d_mem, _ = run(dense, T)
        row.append(f"{d_ms:9.2f} {d_mem:6.2f}")
    except RuntimeError as e:  # OOM
        d_ms = None
        row.append(f"{'OOM':>9} {'':>6}")
    try:
        m_ms, m_mem, (q, k) = run(moba, T)
        density = tile_density(q.detach(), k.detach(), args.block_size, args.topk, args.gating)
        row.append(f"{m_ms:9.2f} {m_mem:6.2f}")
        row.append(f"{d_ms / m_ms:6.2f}x" if d_ms else f"{'-':>7}")
        row.append(f"{density:9.1%}")
    except RuntimeError as e:
        row.append(f"{'OOM':>9} {'':>6}")
    print(" | ".join(row))
    if dev.type == "cuda":
        torch.cuda.empty_cache()
