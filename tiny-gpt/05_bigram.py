# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Grade one batch with an untrained character bigram model."""

from pathlib import Path
from urllib.request import urlopen

import torch
from torch.nn import functional as F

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


def get_batch(data, batch_size=4, block_size=8):
    generator = torch.Generator().manual_seed(1337)
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x, y


def main():
    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    ids = {c: i for i, c in enumerate(alphabet)}
    train = torch.tensor([ids[c] for c in text[: len(text) * 9 // 10]])
    x, y = get_batch(train)

    torch.manual_seed(1337)
    model = torch.nn.Embedding(len(alphabet), len(alphabet))
    logits = model(x)
    b, t, c = logits.shape
    scores = logits.reshape(b * t, c)
    targets = y.reshape(b * t)
    losses = F.cross_entropy(scores, targets, reduction="none")

    # The 3D layout works too, with the vocabulary in the middle.
    grid_losses = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    torch.testing.assert_close(losses.reshape(b, t), grid_losses)

    print(f"Scores:  {tuple(logits.shape)} -> {tuple(scores.shape)}")
    print(f"Targets: {tuple(y.shape)} -> {tuple(targets.shape)}")
    print(f"Both layouts agree at all {b*t} positions.\n")
    print("Position   Input   Target   Chance of target   Loss")
    for i in (0, 1, t - 1, t):
        current = alphabet[x.flatten()[i].item()]
        answer = alphabet[targets[i].item()]
        chance = scores[i].softmax(dim=0)[targets[i]].item()
        print(f"{i+1:>8} {current!r:>7} {answer!r:>8} {chance:>17.2%} {losses[i].item():>7.3f}")

    uniform = F.cross_entropy(torch.zeros_like(scores), targets)
    print(f"\nEqual chances for all {c} characters: {uniform.item():.4f}")
    print(f"Random starting weights, mean loss: {losses.mean().item():.4f}")


if __name__ == "__main__":
    main()
