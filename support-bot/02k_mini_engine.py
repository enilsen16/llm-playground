# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02k_mini_engine.py to trace a one-request engine."""
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm import load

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
    if LIMIT < 1:
        raise ValueError("Choose a positive output limit.")
    model, tokenizer = load(MODEL)
    prompt = prompt_ids(tokenizer, PRODUCT)
    print(MODEL, mx.default_device(), PRODUCT)
    reference = trace(model, tokenizer, prompt, forget=False)
    broken = trace(model, tokenizer, prompt, forget=True)

    # Replay the reference in one causal pass. Each position predicts the next.
    replay = model(mx.array([prompt + reference[:-1]]))[0, len(prompt) - 1:, :]
    assert mx.argmax(replay, axis=-1).tolist() == reference, "Replay mismatch"
    assert broken == [reference[0]] * LIMIT, "Unexpected first token or early stop"
    print("Verified every reference pick and the repeated first pick.")


if __name__ == "__main__":
    main()
