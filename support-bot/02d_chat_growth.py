# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Trace a conversation on Apple silicon. Run uv run support-bot/02d_chat_growth.py."""
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: clear the cache between turns, or reverse the catalog.
KEEP_CACHE = True
REVERSE_CATALOG = False
LAST_QUESTION = "What color was the first cap I asked about?"
CATALOG = ["CAP-741 is green.", "CAP-714 is red."]


def prompt(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(text, add_special_tokens=False)


def answer(model, tokenizer, ids, cache, used):
    """The cache already covers the first 'used' positions of this prompt."""
    pending = ids[used:]
    reply = []
    probabilities = []
    for _ in range(12):
        hidden = model.model(mx.array([pending]), cache=cache)
        logits = model.lm_head(hidden[:, -1:, :])[0, 0].astype(mx.float32)
        probabilities.append(mx.softmax(logits))
        pick = mx.argmax(logits).item()
        if pick == tokenizer.eos_token_id:
            # The stop token was picked but never sent through the layers.
            assert all(layer.offset == len(ids) + len(reply) for layer in cache)
            return reply, mx.stack(probabilities)
        reply.append(pick)
        pending = [pick]
    raise RuntimeError("Expected a short color followed by a stop token.")


def chat(model, tokenizer, codes):
    catalog = CATALOG[::-1] if REVERSE_CATALOG else CATALOG
    system = "Reply with just the lowercase color. Use the conversation to resolve references."
    messages = [{"role": "system", "content": "\n".join([system, *catalog])}]
    questions = [f"What color is {code}?" for code in codes] + [LAST_QUESTION]
    cache = make_prompt_cache(model)
    saved = []
    print("\nCatalog:", *catalog)
    print("Questions about", " then ".join(codes))
    for turn, question in enumerate(questions, 1):
        messages.append({"role": "user", "content": question})
        ids = prompt(tokenizer, messages)
        # Reuse only exact, complete prefixes. Rebuild if retokenization changed one.
        if not KEEP_CACHE or ids[:len(saved)] != saved or len(ids) <= len(saved):
            cache = make_prompt_cache(model)
            saved = []
        used = len(saved)
        reply, probs = answer(model, tokenizer, ids, cache, used)
        saved = ids + reply

        # Independent check. Give the full transcript to an empty cache each time.
        fresh, baseline = answer(model, tokenizer, ids, make_prompt_cache(model), 0)
        assert reply == fresh, "Different greedy answers"
        gap = mx.max(mx.abs(probs - baseline)).item()
        color = tokenizer.decode(reply)
        print(f"{turn}. {question}  ->  {color}")
        print(f"   {len(ids)} prompt positions = {used} reused + {len(ids)-used} processed")
        print(f"   Empty cache processed all {len(ids)}. Same answer. "
              f"Largest probability gap {gap * 100:.4f} percentage points.")
        print(f"   After reply: {len(saved)} cached positions. Stop token still pending.")
        messages.append({"role": "assistant", "content": color})
    return color


if __name__ == "__main__":
    model, tokenizer = load(MODEL)
    print(MODEL, mx.default_device())
    first = chat(model, tokenizer, ["CAP-714", "CAP-741"])
    second = chat(model, tokenizer, ["CAP-741", "CAP-714"])
    print(f"Same last question, different histories. Final answers: {first} / {second}")
