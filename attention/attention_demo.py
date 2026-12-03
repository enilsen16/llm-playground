# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers"]
# ///
"""Lesson 1 demo: watch real attention heads inside GPT-2 (a small, old LLM).

Run:  uv run attention_demo.py
      uv run attention_demo.py "Your own sentence here" --layer 4 --head 11
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager")


def run(text):
    """Feed text through the model. Return tokens, attention, and next-token guesses."""
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model(**ids, output_attentions=True)
    tokens = [t.replace("Ġ", "") for t in tok.convert_ids_to_tokens(ids["input_ids"][0])]
    # attention[layer][head][reader][source] = how much `reader` looks at `source`
    attention = torch.stack(out.attentions)[:, 0]
    probs = torch.softmax(out.logits[0, -1], dim=-1)
    return tokens, attention, probs


def show_tokens(text, tokens):
    print(f'\nText:   "{text}"')
    print("Tokens: " + " | ".join(tokens))


def show_head(tokens, attention, layer, head):
    """For every token, show which earlier token this head looks at most."""
    print(f"\n  Layer {layer}, head {head}: each word -> the word it looks at most")
    grid = attention[layer, head]
    for reader in range(1, len(tokens)):
        source = int(grid[reader].argmax())
        weight = float(grid[reader, source])
        bar = "#" * round(weight * 20)
        print(f"    {tokens[reader]:>10} -> {tokens[source]:<10} {bar} {weight:.0%}")


def show_guesses(probs, count=5):
    print("\n  The model's top guesses for the next token:")
    top = torch.topk(probs, count)
    for p, i in zip(top.values, top.indices):
        print(f"    {tok.decode(i)!r:>12} {'#' * round(float(p) * 40)} {float(p):.0%}")


def lesson():
    trophy = "The trophy didn't fit in the suitcase because it was too big."
    tokens, attention, _ = run(trophy)

    print("=" * 70)
    print("1. TEXT BECOMES TOKENS")
    print("=" * 70)
    show_tokens(trophy, tokens)
    print("\n  Notice \"didn't\" is split into pieces. The model sees chunks, not words.")

    print("\n" + "=" * 70)
    print("2. ATTENTION ONLY LOOKS BACKWARD")
    print("=" * 70)
    forward = float(torch.triu(attention, diagonal=1).max())
    layers, heads = attention.shape[:2]
    print(f"\n  This model has {layers} layers x {heads} heads = {layers * heads} attention heads.")
    print(f"  Most attention any word pays to a LATER word, across all of them: {forward:.0%}")

    print("\n" + "=" * 70)
    print('3. A HEAD WHOSE QUESTION IS: "what word came just before me?"')
    print("=" * 70)
    show_head(tokens, attention, layer=4, head=11)

    print("\n" + "=" * 70)
    print('4. A HEAD WHOSE QUESTION IS: "have I seen this before? what came next?"')
    print("=" * 70)
    story = "Yesterday Mr Dursley went to the shop. Later that day, Mr D"
    tokens, attention, probs = run(story)
    show_tokens(story, tokens)
    print("\n  Most rows point at the first word. That is where this head rests when it")
    print("  has nothing to copy. The name appears twice, so watch the last row:")
    print("  the second 'D' looks back at what FOLLOWED 'D' the first time.")
    show_head(tokens, attention, layer=5, head=5)
    print("\n  That lets the model copy the rest of the name:")
    show_guesses(probs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?")
    parser.add_argument("--layer", type=int, default=4)
    parser.add_argument("--head", type=int, default=11)
    args = parser.parse_args()

    if args.text is None:
        lesson()
    else:
        tokens, attention, probs = run(args.text)
        show_tokens(args.text, tokens)
        show_head(tokens, attention, args.layer, args.head)
        show_guesses(probs)
