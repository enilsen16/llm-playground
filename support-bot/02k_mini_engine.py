# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02k_mini_engine.py with --cache to check KV reuse."""
import argparse
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: set LIMIT to 2, or ask about CAP-714 instead.
LIMIT = 6
PRODUCT = "CAP-741"


def prompt_ids(tokenizer, product):
    messages = [
        {"role": "system", "content": "Shop catalog: CAP-714 is red. CAP-741 is green."},
        {"role": "user", "content": f"What color is {product}? Answer in the format "
         "'It is [color].' Omit quotes."},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


@dataclass(frozen=True)
class Step:
    input_length: int
    token: int
    stop: bool
    cached_positions: int = 0


def generate(model, prompt, stops, limit, *, forget=False):
    """Yield one greedy decision at a time. Recompute every input position."""
    history = list(prompt)
    for _ in range(limit):
        scores = model(mx.array([history]))[0, -1, :]
        token = mx.argmax(scores).item()
        yield Step(len(history), token, token in stops)
        if token in stops:
            return
        if not forget:
            history.append(token)


def generate_cached(model, prompt, stops, limit):
    """One fresh KV cache per request. Only send positions absent from the cache."""
    cache = make_prompt_cache(model)
    inputs = prompt
    for _ in range(limit):
        scores = model(mx.array([inputs]), cache=cache)[0, -1, :]
        token = mx.argmax(scores).item()
        positions = cache[0].size()
        assert all(layer.size() == positions for layer in cache)
        yield Step(len(inputs), token, token in stops, positions)
        if token in stops:
            return
        inputs = [token]


def compare_cache(model, tokenizer, prompt, limit):
    args = model, prompt, tokenizer.eos_token_ids, limit
    reference = list(generate(*args))
    cached = list(generate_cached(*args))
    print("Step   Full input   Cached input   KV after call   Both picked")
    visible = []
    for i, (full, fast) in enumerate(zip(reference, cached, strict=True), 1):
        assert (fast.token, fast.stop) == (full.token, full.stop), f"Pick {i} changed"
        assert fast.cached_positions == full.input_length == len(prompt) + i - 1
        assert fast.input_length == (len(prompt) if i == 1 else 1)
        pick = "<end>" if fast.stop else repr(tokenizer.decode([fast.token]))
        print(f"{i:4} {full.input_length:12} {fast.input_length:14} "
              f"{fast.cached_positions:15}   {pick}")
        if not fast.stop:
            visible.append(fast.token)
    print("Both replies:", tokenizer.decode(visible))
    print("Total input positions processed (full / cached):",
          sum(s.input_length for s in reference), "/", sum(s.input_length for s in cached))
    print("These counts exclude attention reads of earlier keys and values.")


def trace(model, tokenizer, prompt, *, forget):
    print("\n" + ("Broken loop" if forget else "Reference loop"))
    visible = []
    decisions = []
    reason = "output limit"
    for step in generate(model, prompt, tokenizer.eos_token_ids, LIMIT, forget=forget):
        seen = step.input_length - len(prompt)
        suffix = tokenizer.decode(visible[:seen]) if seen else ""
        decisions.append(step.token)
        if step.stop:
            reason, pick = "end token", "<end>"
        else:
            visible.append(step.token)
            pick = repr(tokenizer.decode([step.token]))
        print(f"{len(decisions)}. Read prompt + {suffix!r:<16} "
              f"({step.input_length} tokens) -> {pick}")
    print(f"Customer sees {tokenizer.decode(visible)!r}. Stopped by {reason}.")
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true", help="compare KV reuse with the reference")
    args = parser.parse_args()
    if LIMIT < 1:
        raise ValueError("Choose a positive output limit.")
    model, tokenizer = load(MODEL)
    prompt = prompt_ids(tokenizer, PRODUCT)
    print(MODEL, mx.default_device(), PRODUCT)
    if args.cache:
        compare_cache(model, tokenizer, prompt, LIMIT)
        return
    reference = trace(model, tokenizer, prompt, forget=False)
    broken = trace(model, tokenizer, prompt, forget=True)

    # Replay the reference in one causal pass. Each position predicts the next.
    replay = model(mx.array([prompt + reference[:-1]]))[0, len(prompt) - 1:, :]
    assert mx.argmax(replay, axis=-1).tolist() == reference, "Replay mismatch"
    assert broken == [reference[0]] * LIMIT, "Unexpected first token or early stop"
    print("Verified every reference pick and the repeated first pick.")


if __name__ == "__main__":
    main()
