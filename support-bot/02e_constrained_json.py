# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run on Apple silicon with uv run support-bot/02e_constrained_json.py."""
import json

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: raise the temperature or ask directly for CAP-714.
TEMPERATURES = (0.7, 2.0)
TRIALS = 6
QUESTION = "What color was the first cap I asked about?"
COLORS = ("red", "green")


def prompt(tokenizer):
    messages = [
        {"role": "system", "content": "CAP-741 is green. CAP-714 is red."},
        {"role": "user", "content": "What color is CAP-714?"},
        {"role": "assistant", "content": "red"},
        {"role": "user", "content": "What color is CAP-741?"},
        {"role": "assistant", "content": "green"},
        {"role": "user", "content": QUESTION + ' Reply only with a JSON object with '
         'one field named "color" containing either "red" or "green".'},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def permitted_steps(tokenizer):
    # Each possible prefix points to the token IDs allowed next, including stop.
    steps = {}
    for color in COLORS:
        text = json.dumps({"color": color}, separators=(",", ":"))
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert tokenizer.decode(ids) == text
        for i, token in enumerate(ids + [tokenizer.eos_token_id]):
            steps.setdefault(tuple(ids[:i]), set()).add(token)
    return steps


def generate(model, tokenizer, ids, steps, temperature, seed, trace=False):
    cache = make_prompt_cache(model)
    mx.random.seed(seed)
    reply = []
    pending = ids
    for _ in range(32):
        hidden = model.model(mx.array([pending]), cache=cache)
        scores = model.lm_head(hidden[:, -1:, :])[0, 0].astype(mx.float32)
        if steps is not None:
            allowed = sorted(steps[tuple(reply)])
            # A categorical draw over just these scores gives all other IDs zero chance.
            scores = scores[mx.array(allowed)]
            index = mx.random.categorical(scores / temperature).item()
            token = allowed[index]
            if trace:
                def piece(i):
                    return "STOP" if i == tokenizer.eos_token_id else repr(tokenizer.decode([i]))
                print("  Allowed", " or ".join(map(piece, allowed)), "->", piece(token))
        else:
            token = mx.random.categorical(scores / temperature).item()
        if token == tokenizer.eos_token_id:
            return tokenizer.decode(reply), True
        reply.append(token)
        pending = [token]
    return tokenizer.decode(reply), False


class Fields(list):
    """Keep duplicate fields visible and distinguish objects from arrays."""


def reject_non_json(number):
    raise ValueError(number)


def grade(text):
    try:
        data = json.loads(text, object_pairs_hook=Fields, parse_constant=reject_non_json)
    except ValueError:
        return False, False, False
    fits = isinstance(data, Fields) and any(data == [("color", c)] for c in COLORS)
    return True, fits, fits and data == [("color", "red")]


def main():
    model, tokenizer = load(MODEL)
    ids = prompt(tokenizer)
    steps = permitted_steps(tokenizer)
    print(MODEL, mx.default_device())
    print("First asked about CAP-714 (red), then CAP-741 (green).", QUESTION)
    print("One constrained reply, token by token")
    generate(model, tokenizer, ids, steps, TEMPERATURES[0], 0, trace=True)
    for temp in TEMPERATURES:
        for mode, rule in [("Prompt only", None), ("Constrained", steps)]:
            results = []
            print(f"\n{mode}, temperature {temp}")
            for seed in range(TRIALS):
                text, stopped = generate(model, tokenizer, ids, rule, temp, seed)
                parsed, fits, correct = grade(text)
                if rule is not None:
                    assert stopped and fits
                results.append((parsed, fits, correct))
                print(f"  {seed}: {text!r}", "" if stopped else "(32-token limit)")
            parsed, fits, correct = map(sum, zip(*results))
            print(f"Of {TRIALS}: JSON {parsed}, requested format {fits}, "
                  f"correct formatted answer {correct}")


if __name__ == "__main__":
    main()
