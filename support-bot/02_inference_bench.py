# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Time prefill and decode locally. Run with uv run support-bot/02_inference_bench.py."""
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


def trace(model, inputs, stops):
    # Fresh cache for each request. No earlier run can donate prompt work.
    cache = make_prompt_cache(model)
    ids, times = [], []
    x = inputs
    mx.eval(x)
    mx.synchronize()
    start = perf_counter()
    for _ in range(MAX_NEW):
        # The first pass consumes the prompt. Later passes consume one token.
        logits = model(x, cache=cache)[:, -1, :]
        token = mx.argmax(logits, axis=-1)
        value = token.item()  # Wait for the GPU before recording arrival.
        arrival = (perf_counter() - start) * 1000
        if value in stops:
            break
        ids.append(value)
        times.append(arrival)
        x = token[:, None]
    if len(ids) < 2:
        raise RuntimeError("Need at least two output tokens to time a gap.")
    return ids, times


def gap(times):
    return (times[-1] - times[0]) / (len(times) - 1)


def report(tokenizer, size, runs):
    ids, times = sorted(runs, key=lambda run: run[1][0])[len(runs) // 2]
    ttft = median(t[0] for _, t in runs)
    mean_gap = median(gap(t) for _, t in runs)
    print(f"\n{size} prompt tokens. First token in {ttft:.2f} ms.")
    print(f"Later tokens: {mean_gap:.2f} ms apart, {1000/mean_gap:.1f} tokens/s.")
    print("First token times (ms):", [round(t[0], 2) for _, t in runs])
    print("Mean gaps (ms):", [round(gap(t), 2) for _, t in runs])
    print("Trace from the run with the median first token time:")
    print("  Phase     Input tokens   Elapsed ms   Token")
    for i, (value, time) in enumerate(zip(ids, times)):
        phase = "decode" if i else "prefill"
        print(f"  {phase:8} {1 if i else size:12d} {time:12.2f}   {tokenizer.decode([value])!r}")
    print("Reply:", tokenizer.decode(ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=EXTRA_ROWS, help="extra catalog rows")
    args = parser.parse_args()
    if not 1 <= args.rows <= 500:
        parser.error("--rows must be between 1 and 500")
    model, tokenizer = load(MODEL)
    prompts = [prompt(tokenizer, rows) for rows in (0, args.rows)]
    stops = set(tokenizer.eos_token_ids)
    print(f"{MODEL} on {mx.default_device()}. One warm-up per length, then {REPEATS} runs.")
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
