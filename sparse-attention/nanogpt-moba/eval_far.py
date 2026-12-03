"""
Loss on the tokens where far context should help, for several checkpoints at once.

    python eval_far.py --out_dirs out-mac-dense,out-mac-moba,out-mac-window

Average loss hides long-range use, because most tokens can be predicted from the last
few sentences. This script sorts each target token by where it last appeared in the
context:
  new          not earlier in the context at all
  near repeat  somewhere in the last --near tokens
  far repeat   earlier in the context, but only more than --near tokens back
               (a character's name that comes back, for example)
With --near 512, a 512-token sliding window can never see a far repeat. If MoBA's picks
find useful distant text, MoBA should beat the window on far repeats.

All checkpoints see the same text, so the differences are paired. The +- values are
two standard errors from a bootstrap over the text samples.
"""
import argparse
import os
import random

import numpy as np
import torch

from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument("--out_dirs", default="out-mac-dense,out-mac-moba,out-mac-window")
p.add_argument("--dataset", default="pg19")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
p.add_argument("--samples", type=int, default=100)
p.add_argument("--near", type=int, default=512)
p.add_argument("--seed", type=int, default=1337)
args = p.parse_args()
dev = torch.device(args.device)
CLASSES = ["new", "near repeat", "far repeat"]


def load(out_dir):
    ckpt = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location=dev)
    model = GPT(GPTConfig(**ckpt["model_args"]))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    return model.eval().to(dev)


@torch.no_grad()
def per_token_loss(model, x, y):
    h = model.transformer.wte(x)
    rope = None
    if model.config.pos_emb == "learned":
        h = h + model.transformer.wpe(torch.arange(x.size(1), device=dev))
    else:
        rope = (model.rope_cos[: x.size(1)], model.rope_sin[: x.size(1)])
    for block in model.transformer.h:
        h = block(h, rope)
    logits = model.lm_head(model.transformer.ln_f(h))
    return torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")[0]


def classify(x, y, near):
    """0 = new, 1 = near repeat, 2 = far repeat, for each target y[t] given context x[:t+1]."""
    last, cls = {}, np.empty(len(y), dtype=np.int64)
    for t in range(len(y)):
        last[x[t]] = t
        prev = last.get(y[t])
        cls[t] = 0 if prev is None else (1 if t - prev < near else 2)
    return cls


out_dirs = args.out_dirs.split(",")
models = {d: load(d) for d in out_dirs}
T = min(m.config.block_size for m in models.values())
data = np.memmap(os.path.join("data", args.dataset, "val.bin"), dtype=np.uint16, mode="r")
rng = random.Random(args.seed)

# sums[d][s, c] = summed loss of model d on class c in sample s; counts[s, c] = tokens.
sums = {d: np.zeros((args.samples, 3)) for d in out_dirs}
counts = np.zeros((args.samples, 3))
for s in range(args.samples):
    i = rng.randrange(len(data) - T - 1)
    x = data[i: i + T].astype(np.int64)
    y = data[i + 1: i + 1 + T].astype(np.int64)
    cls = classify(x.tolist(), y.tolist(), args.near)
    xt, yt = torch.from_numpy(x)[None].to(dev), torch.from_numpy(y)[None].to(dev)
    for d, model in models.items():
        loss = per_token_loss(model, xt, yt).cpu().numpy()
        sums[d][s] = np.bincount(cls, weights=loss, minlength=3)
    counts[s] = np.bincount(cls, minlength=3)

boot = np.random.default_rng(args.seed).integers(0, args.samples, (2000, args.samples))


def mean_and_err(total, n):
    """Mean loss per token over all samples, and two bootstrap standard errors."""
    means = total[boot].sum(1) / n[boot].sum(1)
    return total.sum() / n.sum(), 2 * means.std()


names = [os.path.basename(d.rstrip("/")).removeprefix("out-mac-") for d in out_dirs]
print(f"{args.samples} samples of {T} tokens; near = last {args.near} tokens\n")
print(f"{'tokens':<13}{'share':>7}" + "".join(f"{n:>10}" for n in names))
for c, label in enumerate(CLASSES + ["all"]):
    n = counts.sum(1) if label == "all" else counts[:, c]
    row = f"{label:<13}{n.sum() / counts.sum():>7.1%}"
    for d in out_dirs:
        total = sums[d].sum(1) if label == "all" else sums[d][:, c]
        row += f"{total.sum() / n.sum():>10.4f}"
    print(row)

base = out_dirs[-1]
print(f"\ndifference from {names[-1]} (negative = better than {names[-1]}), +- two standard errors")
for d, name in zip(out_dirs[:-1], names[:-1]):
    parts = []
    for c, label in enumerate(CLASSES + ["all"]):
        n = counts.sum(1) if label == "all" else counts[:, c]
        diff = (sums[d] - sums[base]).sum(1) if label == "all" else (sums[d] - sums[base])[:, c]
        m, e = mean_and_err(diff, n)
        parts.append(f"{label} {m:+.4f} +- {e:.4f}")
    print(f"  {name:<8} " + "   ".join(parts))
