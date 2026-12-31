# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Compare storage formats, then inspect one real next-token score vector on Apple silicon."""
import argparse
import math

import mlx.core as mx

# KNOBS TO BREAK IT: try --value 1003, or --rulers-only to skip model loading.
VALUE = 1001.0
MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
FORMATS = (("FP32", mx.float32), ("FP16", mx.float16), ("BF16", mx.bfloat16))


def store(values, dtype):
    original = mx.array(values, dtype=mx.float32)
    stored = original.astype(dtype)
    mx.eval(stored)  # Materialize the rounded values before reading them back.
    return stored.astype(mx.float32).tolist(), stored.nbytes


def label(value):
    return "overflow" if math.isinf(value) else f"{value:,.9g}"


def rulers(value):
    print("Same inputs, three number formats. Overflow means positive infinity here.")
    print(f"{'Format':<8} {'1,000':>12} {label(value):>14} {'70,000':>13}   Bytes for all three")
    for name, dtype in FORMATS:
        (a, b, c), size = store([1000, value, 70000], dtype)
        print(f"{name:<8} {label(a):>12} {label(b):>14} {label(c):>13}   {size}")
    print("Distinct marks between 1,000 and 1,008 on a half-point test grid:")
    samples = [1000 + i / 2 for i in range(17)]
    for name, dtype in FORMATS[1:]:
        rounded, _ = store(samples, dtype)
        print(name, *dict.fromkeys(rounded))
    print("Converting rounded numbers back to FP32 preserves the rounding.")


def inspect_scores():
    from mlx_lm import load

    model, tok = load(MODEL)
    question = "What color is CAP-741? Reply with one color word."
    messages = [
        {"role": "system", "content": "Shop catalog: CAP-714 is red. CAP-741 is green."},
        {"role": "user", "content": question},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    scores = model(mx.array([ids]))[0, -1]
    mx.eval(scores)
    leaders = mx.argsort(-scores)[:2].tolist()
    print(f"\n{MODEL}\n{question}")
    print(f"Model output: {scores.dtype}, {scores.size:,} raw next-token scores.")
    print("One model pass. Only the returned scores are converted below.")
    print(f"{'Format':<8} {'Vector bytes':>13}   Original top two tokens and scores    Greedy pick")
    for name, dtype in FORMATS:
        converted = scores.astype(dtype)
        mx.eval(converted)
        pair = ", ".join(f"{tok.decode([i])!r} {converted[i].item():g}" for i in leaders)
        pick = mx.argmax(converted).item()
        print(f"{name:<8} {converted.nbytes:>13,}   {pair:<37} {tok.decode([pick])!r}")
    print("Vector bytes cover only the score array, not the whole model.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--value", type=float, default=VALUE, help="Number between 1000 and 1008")
    parser.add_argument("--rulers-only", action="store_true")
    args = parser.parse_args()
    if not 1000 <= args.value <= 1008:
        parser.error("Choose a value from 1000 through 1008.")
    print(mx.default_device())
    rulers(args.value)
    if not args.rulers_only:
        inspect_scores()


if __name__ == "__main__":
    main()
