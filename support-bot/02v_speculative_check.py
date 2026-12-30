# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""One speculative round with a scripted draft and a real greedy target on Apple silicon."""
import argparse

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: try --draft right, --draft early or --draft short.
DRAFTS = {"wrong": "It is blue.", "right": "It is green.",
          "early": "The cap is green.", "short": "It is"}
LIMIT = 20


def prompt_ids(tok):
    messages = [
        {"role": "system", "content": "Shop catalog: CAP-714 is red. CAP-741 is green."},
        {"role": "user", "content": "What color is CAP-741? "
         "Answer in the format 'It is [color].' Omit quotes."},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def finish(model, cache, pending, stops):
    """Pick one token per pass until the stop token, including it in the trace."""
    result = []
    for _ in range(LIMIT):
        scores = model(mx.array([pending]), cache=cache)[0, -1]
        pick = mx.argmax(scores).item()
        result.append(pick)
        if pick in stops:
            return result
        pending = [pick]
    raise RuntimeError("Unexpectedly long reply. Check the prompt or raise LIMIT.")


def verify(model, tok, prompt, draft):
    cache = make_prompt_cache(model)
    # The last prompt position predicts draft[0]. Each draft position predicts
    # the following token, so we also get one pick beyond the draft.
    scores = model(mx.array([prompt + draft]), cache=cache)
    picks = mx.argmax(scores[0, len(prompt) - 1:], axis=-1).tolist()
    accepted = 0
    print("Draft token    Target pick    Decision")
    for i, guess in enumerate(draft):
        if i != accepted:
            action = "discard (based on rejected text)"
        elif guess == picks[i]:
            action = "accept"
            accepted += 1
        else:
            action = "replace with target pick"
        print(f"{tok.decode([guess])!r:14} {tok.decode([picks[i]])!r:14} {action}")

    # Only positions before the mismatch can stay in the KV cache.
    rejected = len(draft) - accepted
    if rejected:
        trim_prompt_cache(cache, rejected)
    assert all(layer.offset == len(prompt) + accepted for layer in cache)
    pending = picks[accepted]
    label = "Correction" if rejected else "Bonus pick"
    stop = pending in tok.eos_token_ids
    print(f"Accepted {accepted}/{len(draft)} draft tokens. Trimmed {rejected} KV positions.")
    print(f"{label}: {'<stop>' if stop else repr(tok.decode([pending]))}")
    result = draft[:accepted] + [pending]
    print("Visible after one pass:", tok.decode(result[:-1] if stop else result))
    if not stop:
        # Process the correction or bonus before trusting any further prediction.
        result += finish(model, cache, [pending], tok.eos_token_ids)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", choices=DRAFTS, default="wrong")
    args = parser.parse_args()
    model, tok = load(MODEL)
    prompt = prompt_ids(tok)
    draft = tok.encode(DRAFTS[args.draft], add_special_tokens=False)
    print("Scripted draft:", DRAFTS[args.draft])
    result = verify(model, tok, prompt, draft)
    baseline = finish(model, make_prompt_cache(model), prompt, tok.eos_token_ids)
    print("Verified reply:", tok.decode(result[:-1]))
    print("Greedy baseline:", tok.decode(baseline[:-1]))
    if result != baseline:
        raise RuntimeError("Token IDs differ. Check the trace for a changed greedy pick.")
    print("Same token IDs, including the stop token. This is a correctness demo, not a timer.")


if __name__ == "__main__":
    main()
