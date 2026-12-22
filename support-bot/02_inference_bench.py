# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Time prefill and decode locally. Add --compare-cache to repeat without KV reuse."""
import argparse
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: lengthen the catalog or cut the answer short.
EXTRA_ROWS = 100
MAX_NEW = 20
REPEATS = 5


def prompt(tokenizer, extra):
    colors = ("white", "black", "yellow", "purple")
    catalog = "".join(f"HAT-{100+i} is {colors[i % 4]}.\n" for i in range(extra))
    system = (
        "You handle support for Pinewhistle Pennants. Use this catalog.\n"
        + catalog + "CAP-741 is green.\nCAP-714 is red."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "What color is CAP-714? Reply in this exact format: "
         "'The color of CAP-714 is [color].' Omit the quotes."},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return mx.array([tokenizer.encode(text, add_special_tokens=False)])


def trace(model, inputs, stops, cached=True):
    # Fresh cache for each request. No earlier run can donate prompt work.
    cache = make_prompt_cache(model) if cached else None
    ids, times = [], []
    x = inputs
    mx.eval(x)
    mx.synchronize()
    start = perf_counter()
    for _ in range(MAX_NEW):
        # Both paths start with the same prompt and pick the highest score.
        logits = model(x, cache=cache)[:, -1, :]
        token = mx.argmax(logits, axis=-1)
        value = token.item()  # Wait for the GPU before recording arrival.
        arrival = (perf_counter() - start) * 1000
        if value in stops:
            break
        ids.append(value)
        times.append(arrival)
        # Without the cache, rebuild every earlier position at every step.
        x = token[:, None] if cached else mx.concatenate([x, token[:, None]], axis=1)
    if len(ids) < 2:
        raise RuntimeError("Need at least two output tokens to time a gap.")
    return ids, times


def gap(times):
    return (times[-1] - times[0]) / (len(times) - 1)


def report(tokenizer, size, runs, cached=True):
    ids, times = sorted(runs, key=lambda run: run[1][0])[len(runs) // 2]
    ttft = median(t[0] for _, t in runs)
    mean_gap = median(gap(t) for _, t in runs)
    print(f"\n{size} prompt tokens. KV cache {'on' if cached else 'off'}.")
    print(f"First token in {ttft:.2f} ms. Last visible token in {median(t[-1] for _, t in runs):.2f} ms.")
    print(f"Later tokens: {mean_gap:.2f} ms apart, {1000/mean_gap:.1f} tokens/s.")
    print("First token times (ms):", [round(t[0], 2) for _, t in runs])
    print("Mean gaps (ms):", [round(gap(t), 2) for _, t in runs])
    print("Trace from the run with the median first token time:")
    print("  Phase     Input tokens   Elapsed ms   Token")
    for i, (value, time) in enumerate(zip(ids, times)):
        phase = "decode" if i else "prefill"
        width = 1 if cached and i else size + i
        print(f"  {phase:8} {width:12d} {time:12.2f}   {tokenizer.decode([value])!r}")
    print("Reply:", tokenizer.decode(ids))
    return mean_gap


def compare(model, tokenizer, inputs, stops):
    runs = {True: [], False: []}
    for cached in runs:
        trace(model, inputs, stops, cached)
    for trial in range(REPEATS):
        for cached in ((True, False) if trial % 2 == 0 else (False, True)):
            runs[cached].append(trace(model, inputs, stops, cached))
    gaps = {mode: report(tokenizer, inputs.shape[1], group, mode)
            for mode, group in runs.items()}
    replies = {tuple(ids) for group in runs.values() for ids, _ in group}
    if len(replies) != 1:
        raise RuntimeError("Token sequences differ. Inspect both traces before comparing speed.")
    print(f"Identical replies. Decode speedup from KV reuse: {gaps[False]/gaps[True]:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=EXTRA_ROWS, help="extra catalog rows")
    parser.add_argument("--compare-cache", action="store_true", help="time both cache modes")
    args = parser.parse_args()
    if not 1 <= args.rows <= 500:
        parser.error("--rows must be between 1 and 500")
    model, tokenizer = load(MODEL)
    prompts = [prompt(tokenizer, rows) for rows in (0, args.rows)]
    stops = set(tokenizer.eos_token_ids)
    print(f"{MODEL} on {mx.default_device()}. One warm-up per setting, then {REPEATS} runs.")
    if args.compare_cache:
        for inputs in prompts:
            compare(model, tokenizer, inputs, stops)
        return
    for inputs in prompts:
        trace(model, inputs, stops)
    runs = [[], []]
    for trial in range(REPEATS):
        for index in ((0, 1) if trial % 2 == 0 else (1, 0)):
            runs[index].append(trace(model, prompts[index], stops))
    for inputs, results in zip(prompts, runs):
        report(tokenizer, inputs.shape[1], results)
    replies = {tuple(ids) for group in runs for ids, _ in group}
    print(f"Distinct token sequences across timed runs: {len(replies)}")


if __name__ == "__main__":
    main()
