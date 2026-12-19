# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Trace an untrained bigram model as it adds one character at a time."""

import argparse
from pathlib import Path
from urllib.request import urlopen

import torch

SOURCE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)


def tiny_shakespeare():
    path = Path(__file__).with_name("input.txt")
    if not path.exists():
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


@torch.inference_mode()
def generate(model, tokens, alphabet, steps, temperature, seed):
    rng = torch.Generator().manual_seed(seed)
    print("Step   Last character   Sampled next   Chance of that pick")
    for step in range(steps):
        # Keep the whole sequence, but use the scores from the last position.
        logits = model(tokens)
        last_scores = logits[:, -1, :]
        probabilities = torch.softmax(last_scores / temperature, dim=-1)
        pick = torch.multinomial(probabilities, 1, generator=rng)
        if step < 10:
            last = alphabet[tokens[0, -1].item()]
            char = alphabet[pick.item()]
            chance = probabilities[0, pick.item()].item()
            print(f"{step+1:4}   {last!r:>14}   {char!r:>12}   {chance:>19.2%}")
        tokens = torch.cat((tokens, pick), dim=1)
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337, help="Sampling seed only")
    args = parser.parse_args()
    alphabet = sorted(set(tiny_shakespeare()))
    if not args.prompt or set(args.prompt) - set(alphabet):
        parser.error("Use a nonempty prompt containing only Tiny Shakespeare characters.")
    if args.steps < 0 or not 0 < args.temperature < float("inf"):
        parser.error("Use a nonnegative step count and a positive finite temperature.")

    torch.manual_seed(1337)  # Same initial weights as 05_bigram.py
    model = torch.nn.Embedding(len(alphabet), len(alphabet)).requires_grad_(False)
    tokens = torch.tensor([[alphabet.index(c) for c in args.prompt]])
    output = generate(model, tokens, alphabet, args.steps, args.temperature, args.seed)
    print(f"\nInput shape {tuple(tokens.shape)} -> output shape {tuple(output.shape)}")
    print("".join(alphabet[i] for i in output[0].tolist()))


if __name__ == "__main__":
    main()
