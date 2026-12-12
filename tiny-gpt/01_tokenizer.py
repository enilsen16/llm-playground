# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Tiny GPT 1: inspect the character IDs before training a model.

    uv run tiny-gpt/01_tokenizer.py
    uv run tiny-gpt/01_tokenizer.py "To be, or not to be"
"""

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
        print("Downloading Tiny Shakespeare once (1.1 MB)...")
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", nargs="?", default="THE CAT SAT")
    args = parser.parse_args()
    text = tiny_shakespeare()

    # Use the same alphabet for the entire book and every sample.
    alphabet = sorted(set(text))
    char_to_id = {char: i for i, char in enumerate(alphabet)}

    def encode(s):
        return torch.tensor([char_to_id[char] for char in s], dtype=torch.long)

    def decode(ids):
        return "".join(alphabet[i] for i in ids.tolist())

    unknown = sorted(set(args.sample) - set(alphabet))
    if unknown:
        parser.error(f"These characters have no ID in Tiny Shakespeare: {unknown!r}")

    ids = encode(args.sample)
    print(f"\nText:    {args.sample!r}")
    print("Tokens: ", " ".join(f"{char!r:>4}" for char in args.sample))
    print("IDs:    ", " ".join(f"{i:4}" for i in ids.tolist()))
    print(f"Decoded: {decode(ids)!r}")

    # Our first telemetry: what is actually going into the model?
    data = encode(text)
    assert decode(data) == text, "Encoding lost information"
    print("\nTiny Shakespeare | input telemetry")
    print(f"Vocabulary: {len(alphabet)} unique characters")
    print(f"Tensor: {data.numel():,} IDs, shape {tuple(data.shape)}, {data.dtype}")
    print("Full text round trip: exact match")
    print("\nFive most frequent tokens (including whitespace):")
    counts = torch.bincount(data)
    for i in counts.topk(5).indices.tolist():
        share = counts[i].item() / data.numel()
        print(f"{alphabet[i]!r:>4}  {share:6.2%}  {'█' * round(share * 200)}")


if __name__ == "__main__":
    main()
