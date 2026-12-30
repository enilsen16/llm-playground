# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02r_kv_transfer.py to compare waiting, rebuilding and copying."""
import argparse
from io import BytesIO
from math import isfinite
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: --gb-per-sec 0.1 --wait 900 makes both copying and waiting expensive.
BLOCK, ROWS, TRIALS = 16, 330, 5
QUESTIONS = [("CAP-714", "red"), ("CAP-741", "green")]


def prompt(tok, code=None):
    hats = [f"HAT-{100+i} is white." for i in range(ROWS)]
    text = "\n".join(hats + ["CAP-741 is green.", "CAP-714 is red."])
    system = "Use this catalog. Reply with just the lowercase color.\n" + text
    messages = [dict(role="system", content=system)]
    if code:
        messages.append(dict(role="user", content=f"What color is {code}?"))
    chat = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=bool(code))
    return tok.encode(chat, add_special_tokens=False)


def prepare(model, prefix):
    cache = make_prompt_cache(model)
    model.model(mx.array([prefix]), cache=cache)
    tensors = {f"{i}.{field}": x for i, layer in enumerate(cache)
               for field, x in zip(("k", "v"), layer.keys_and_values(), strict=True)}
    mx.eval(tensors)
    return tensors


def pack_and_restore(tensors):
    # A real round trip in memory on one Mac. Only the link between servers is simulated.
    packet = BytesIO()
    mx.save_safetensors(packet, tensors)
    size = packet.tell()
    packet.seek(0)
    restored = mx.load(packet, format="safetensors")
    mx.eval(restored)
    if tensors.keys() != restored.keys() or not all(
        mx.array_equal(original, restored[name]).item() for name, original in tensors.items()
    ):
        raise RuntimeError("The restored keys or values changed.")
    return restored, size


def first(model, ids, prefix, tensors):
    mx.synchronize()
    start = perf_counter()
    cache = make_prompt_cache(model)
    used = len(prefix)
    if used:
        if ids[:used] != prefix or used >= len(ids):
            raise ValueError("Need an exact prefix and at least one new token.")
        for i, layer in enumerate(cache):
            layer.state = tensors[f"{i}.k"], tensors[f"{i}.v"], used
    hidden = model.model(mx.array([ids[used:]]), cache=cache)
    scores = model.lm_head(hidden[:, -1:, :])[0, 0]
    token = mx.argmax(scores).item()
    mx.synchronize()
    return (perf_counter() - start) * 1000, token


def measure(model, tok):
    catalog = prompt(tok)
    prefix = catalog[:len(catalog) // BLOCK * BLOCK]
    original = prepare(model, prefix)
    restored, size = pack_and_restore(original)
    print(f"{len(prefix)} positions in {len(prefix)//BLOCK} blocks, {len(original)} KV arrays")
    print(f"Serialized cache: {size:,} bytes ({size/1e6:.2f} MB). All arrays matched.")
    paths = [(prefix, original), ([], {}), (prefix, restored)]
    times = [[], [], []]
    for trial in range(TRIALS + 1):
        code, color = QUESTIONS[trial % len(QUESTIONS)]
        ids = prompt(tok, code)
        picks = set()
        for j in range(3):
            i = (trial + j) % 3
            elapsed, token = first(model, ids, *paths[i])
            picks.add(token)
            if trial:
                times[i].append(elapsed)
        if len(picks) != 1 or tok.decode(list(picks)).strip() != color:
            raise RuntimeError(f"First-token check failed for {code}.")
        print(f"{trial or 'Warm-up'}: {code}, {len(ids)-len(prefix)} new tokens, all chose {color}.")
    for label, samples in zip(("Local", "Rebuild", "Restored"), times, strict=True):
        print(label, "measured ms:", [round(t, 2) for t in samples])
    return size, [median(samples) for samples in times]


def estimates(size, times, wait, gb_per_sec):
    # Effective throughput includes handoff costs. Decimal GB/s, and no overlap.
    local, fresh, restored = times
    transfer_ms = size / (gb_per_sec * 1e6)
    return {"wait": wait + local, "rebuild": fresh, "copy": transfer_ms + restored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=float, default=150, help="A's queue in ms")
    parser.add_argument("--gb-per-sec", type=float, default=2, help="Effective gigabytes per second")
    args = parser.parse_args()
    if not isfinite(args.wait) or args.wait < 0 or not isfinite(args.gb_per_sec) or args.gb_per_sec <= 0:
        parser.error("Use a finite nonnegative wait and a finite positive transfer rate.")
    mx.set_default_device(mx.gpu)
    model, tok = load(MODEL)
    size, times = measure(model, tok)
    print("Measured median ms on one GPU:", [round(t, 2) for t in times])
    print("Simulated first-token times. A can send immediately. B is idle.")
    for wait, rate in dict.fromkeys([(args.wait, args.gb_per_sec), (150, 0.5), (900, 0.1)]):
        costs = estimates(size, times, wait, rate)
        winners = [name for name in costs if abs(costs[name] - min(costs.values())) < 1e-9]
        print(f"A queue {wait:g} ms, {rate:g} GB/s:", end=" ")
        print(*(f"{name} {ms:.2f} ms" for name, ms in costs.items()), "->", "/".join(winners))


if __name__ == "__main__":
    main()
