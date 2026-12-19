# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Separate what a character is, where it is, and what comes before it."""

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


def main():
    torch.manual_seed(1337)
    torch.set_num_threads(1)
    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    ids = {c: i for i, c in enumerate(alphabet)}
    train = torch.tensor([ids[c] for c in text[:len(text) * 9 // 10]])

    # The same token table and output layer as before, plus one new table.
    token_table = torch.nn.Embedding(len(ids), 32)
    head = torch.nn.Linear(32, len(ids))
    with torch.random.fork_rng(devices=[]):  # Keep the previous demo's batch sequence.
        position_table = torch.nn.Embedding(8, 32)
    layers = torch.nn.ModuleList([token_table, position_table, head])
    optimizer = torch.optim.AdamW(layers.parameters(), lr=0.001)
    slots = torch.arange(8)

    for _ in range(2000):
        starts = torch.randint(len(train) - 8, (32, 1))
        indices = starts + slots
        # Each of the 32 chunks uses the same eight position vectors.
        x = token_table(train[indices]) + position_table(slots)
        logits = head(x)
        targets = train[indices + 1]
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    words = ["trainers", "brothers"]
    tokens = torch.tensor([[ids[c] for c in word] for word in words])
    with torch.no_grad():
        letters = token_table(tokens)
        positions = position_table(slots)
        combined = letters + positions
        scores = head(combined)
        print("Token vectors + position vectors → combined vectors")
        print(tuple(letters.shape), "+", tuple(positions.shape), "→", tuple(combined.shape))
        print("\nFirst of 32 numbers at each r (rounded):")
        for b, word in enumerate(words):
            for i in (1, 6):
                print(f"{word}  letter {i+1}  {letters[b,i,0]:.4f} + ({positions[i,0]:.4f})"
                      f" = {combined[b,i,0]:.4f}    next letter in the word: {word[i+1]}")

        torch.testing.assert_close(letters[0, 1], letters[0, 6])
        assert combined.shape == (2, 8, 32)
        assert not torch.allclose(combined[0, 1], combined[0, 6])
        assert not torch.allclose(scores[0, 1], scores[0, 6])
        torch.testing.assert_close(scores[0, 1], scores[1, 1])
        torch.testing.assert_close(scores[0, 6], scores[1, 6])
        print("\nMove r from position 2 to 7: the scores change.")
        print("Keep r at position 2 but change t to b: all 65 scores still match.")


if __name__ == "__main__":
    main()
