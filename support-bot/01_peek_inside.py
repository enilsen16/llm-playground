# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run with uv run support-bot/01_peek_inside.py on Apple silicon."""
import argparse
import math
import random

import mlx.core as mx
from mlx_lm import load

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: swap the catalog entry or try a hotter draw.
CODE = "CAP-714"
NEIGHBOR = "CAP-741"
TEMPERATURES = (0.7, 1.0, 2.0, 4.0)  # 4.0 deliberately stresses the sampler.
SEED = 42


def pieces(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert tokenizer.decode(ids) == text
    return " | ".join(repr(tokenizer.decode([i])) for i in ids)


def scores(model, tokenizer, question, color):
    catalog = (
        "You handle support for Pinewhistle Pennants. Use this catalog. "
        f"{CODE} is {color}. {NEIGHBOR} is green. "
        "Reply with just the color, in lowercase."
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": catalog}, {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    logits = model(mx.array([ids]))[0, -1].astype(mx.float32)
    mx.eval(logits)
    return logits


def inspect(tokenizer, logits, draw):
    # Share the exact same raw scores and random draw across all temperatures.
    order = mx.argsort(-logits)
    ranked = logits[order]
    top = order[:5].tolist()
    labels = [repr(tokenizer.decode([i])) for i in top]
    print("Top five next tokens. Each percentage uses the full vocabulary.")
    print("Token             Raw score", *(f"T={t:<7}" for t in TEMPERATURES))
    columns, picks = [], []
    for t in TEMPERATURES:
        if not math.isfinite(t) or t <= 0:
            raise ValueError("Use a positive, finite temperature.")
        probs = mx.softmax(ranked / t)
        assert abs(mx.sum(probs).item() - 1) < 1e-5
        columns.append(probs[:5].tolist())
        index = min(int(mx.sum(mx.cumsum(probs) <= draw).item()), len(logits) - 1)
        picks.append(tokenizer.decode([order[index].item()]))
    for label, score, row in zip(labels, ranked[:5].tolist(), zip(*columns)):
        print(f"{label:18} {score:8.3f}", *(f"{p:9.4%}" for p in row))
    print(f"Same draw ({draw:.4f}) at each temperature:", list(zip(TEMPERATURES, picks)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", choices=[CODE, NEIGHBOR], default=CODE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    model, tokenizer = load(MODEL)
    question = f"What color is {args.code}?"
    print("Question:", pieces(tokenizer, question))
    for code in (CODE, NEIGHBOR):
        print(code, "→", pieces(tokenizer, code))
    draw = random.Random(args.seed).random()
    for color in ("red", "blue"):
        print(f"\nCatalog: {CODE} is {color}. {NEIGHBOR} is green.")
        inspect(tokenizer, scores(model, tokenizer, question, color), draw)


if __name__ == "__main__":
    main()
