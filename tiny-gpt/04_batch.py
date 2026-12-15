# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Inspect a batch of independent Tiny Shakespeare chunks, one prediction at a time."""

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


def get_batch(data, batch_size, block_size, generator):
    if batch_size < 1 or not 1 <= block_size < len(data):
        raise ValueError("Use positive sizes and leave room for the last target.")
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    args = parser.parse_args()

    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    char_to_id = {char: i for i, char in enumerate(alphabet)}
    ids = torch.tensor([char_to_id[c] for c in text], dtype=torch.long)
    cut = len(ids) * 9 // 10
    data = ids[:cut] if args.split == "train" else ids[cut:]
    generator = torch.Generator().manual_seed(args.seed)
    try:
        x, y = get_batch(data, args.batch_size, args.block_size, generator)
    except ValueError as error:
        parser.error(str(error))

    def decode(row):
        return "".join(alphabet[i] for i in row.tolist())

    print(f"{args.split} | shape {tuple(x.shape)} | {y.numel()} next-character targets")
    print("Inputs (X):", x, sep="\n")
    print("Targets (Y):", y, sep="\n")
    for number, (inputs, targets) in enumerate(zip(x, y), start=1):
        print(f"Row {number}: {decode(inputs)!r} -> {decode(targets)!r}")
    print("\nContext -> target in the first row")
    for i, target in enumerate(decode(y[0])):
        print(f"{decode(x[0, :i + 1])!r} -> {target!r}")


if __name__ == "__main__":
    main()
