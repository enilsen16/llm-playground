# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run on Apple silicon with uv run support-bot/02b_prefix_cache.py."""
import argparse
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: shorten the catalog or move a change near the front.
ROWS = 330
REPEATS = 5


def catalog(rows):
    hats = [f"HAT-{100+i} is white." for i in range(rows)]
    return "\n".join(hats + ["CAP-741 is green.", "CAP-714 is red."])


def encode(tokenizer, text, code=None):
    system = "Use this catalog. Reply with just the lowercase color.\n" + text
    messages = [{"role": "system", "content": system}]
    if code is not None:
        messages.append({"role": "user", "content": f"What color is {code}?"})
    chat = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=code is not None
    )
    return tokenizer.encode(chat, add_special_tokens=False)


def match(saved, request):
    # Leave a final input token to produce the next-token scores.
    limit = min(len(saved), len(request) - 1)
    return next((i for i in range(limit) if saved[i] != request[i]), limit)


def prepare(model, ids):
    mx.synchronize()
    start = perf_counter()
    cache = make_prompt_cache(model)
    model.model(mx.array([ids]), cache=cache)
    mx.eval([layer.state[:2] for layer in cache])
    return cache, (perf_counter() - start) * 1000


def first(model, ids, prefix, saved):
    mx.synchronize()
    start = perf_counter()
    cache = make_prompt_cache(model)
    used = match(prefix, ids)
    if used:
        # Each request gets its own cache. Never append questions to the original.
        for layer, original in zip(cache, saved, strict=True):
            k, v, _ = original.state
            layer.state = k[:, :, :used, :], v[:, :, :used, :], used
    hidden = model.model(mx.array([ids[used:]]), cache=cache)
    # Both paths score only the last position on this Qwen model.
    logits = model.lm_head(hidden[:, -1:, :])[0, 0].astype(mx.float32)
    picked = mx.argmax(logits).item()
    ms = (perf_counter() - start) * 1000
    assert all(layer.offset == len(ids) for layer in cache)
    return ms, used, picked, logits


def compare(model, tokenizer, ids, prefix, saved, expected):
    modes = {"fresh": [], "reuse": []}
    reference = None
    delta = 0.0
    for trial in range(REPEATS + 1):
        for mode in (modes if trial % 2 == 0 else reversed(modes)):
            ms, used, picked, logits = first(model, ids, prefix if mode == "reuse" else [], saved)
            if trial:
                modes[mode].append(ms)
            if reference is None:
                reference = picked, logits
            if picked != reference[0]:
                raise RuntimeError("Prefix reuse changed the winning token.")
            delta = max(delta, mx.max(mx.abs(logits - reference[1])).item())
            assert all(layer.offset == len(prefix) for layer in saved)
    answer = tokenizer.decode([reference[0]])
    reused = match(prefix, ids)
    print(f"First token {answer!r}, expected {expected!r}. Max raw score difference {delta:.4f}")
    print(f"Prompt {len(ids)}, reused {reused}, processed {len(ids)-reused}")
    for mode, times in modes.items():
        print(f"{mode:5} median {median(times):.2f} ms", [round(t, 2) for t in times])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=ROWS)
    args = parser.parse_args()
    if not 1 <= args.rows <= 500:
        parser.error("--rows must be between 1 and 500")
    model, tokenizer = load(MODEL)
    text = catalog(args.rows)
    prefix = encode(tokenizer, text)
    print(f"{MODEL} on {mx.default_device()}. One warm-up per case, {REPEATS} timed trials.")
    saved, build = prepare(model, prefix)
    size = sum(x.nbytes for layer in saved for x in layer.state[:2])
    print(f"Saved {len(prefix)} tokens in {build:.2f} ms. KV buffers {size/2**20:.1f} MiB.")
    cases = [
        ("Original", text, "CAP-714", "red"),
        ("Different question", text, "CAP-741", "green"),
        ("Late edit", text.replace("red.", "blue."), "CAP-714", "blue"),
        ("Early edit", text.replace("white.", "black.", 1), "CAP-714", "red"),
    ]
    for label, current, code, expected in cases:
        print(f"\n{label} | What color is {code}?")
        ids = encode(tokenizer, current, code)
        compare(model, tokenizer, ids, prefix, saved, expected)


if __name__ == "__main__":
    main()
