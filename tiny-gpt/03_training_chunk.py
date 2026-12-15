# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""See the next-character targets in one chunk of Tiny Shakespeare."""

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


def training_pair(train, start, block_size):
    # The last target must still belong to the training set.
    if start < 0 or block_size < 1 or start + block_size >= len(train):
        raise ValueError("Choose a positive block size and a start that leaves room for one extra training character.")
    chunk = train[start : start + block_size + 1]
    return chunk[:-1], chunk[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=8)
    args = parser.parse_args()

    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    char_to_id = {char: i for i, char in enumerate(alphabet)}
    data = torch.tensor([char_to_id[c] for c in text], dtype=torch.long)
    train = data[: len(data) * 9 // 10]
    try:
        x, y = training_pair(train, args.start, args.block_size)
    except ValueError as error:
        parser.error(str(error))

    def decode(ids):
        return "".join(alphabet[i] for i in ids.tolist())

    print(f"Inputs  x: {decode(x)!r}  {x.tolist()}")
    print(f"Targets y: {decode(y)!r}  {y.tolist()}")
    print("\nWhat each position can see -> correct next character")
    for i in range(len(x)):
        print(f"{i + 1:2}  {decode(x[:i + 1])!r} -> {alphabet[y[i].item()]!r}")


if __name__ == "__main__":
    main()
