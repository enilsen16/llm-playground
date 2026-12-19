# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Trace two occurrences of r through a 32-dimensional embedding and a language modeling head."""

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

    # The table now stores 32 features for each character.
    embedding = torch.nn.Embedding(len(ids), 32)
    head = torch.nn.Linear(32, len(ids))
    model = torch.nn.Sequential(embedding, head)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # Use the same next-character task, with no position or attention yet.
    for _ in range(2000):
        starts = torch.randint(len(train) - 8, (32, 1))
        positions = starts + torch.arange(8)
        logits = model(train[positions])
        targets = train[positions + 1]
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    word = "trainers"
    tokens = torch.tensor([[ids[c] for c in word]])
    with torch.no_grad():
        vectors = embedding(tokens)
        logits = head(vectors)
        chances = logits.softmax(-1)
        print(word, "→", tokens[0].tolist())
        print("IDs → embeddings → logits")
        print(tuple(tokens.shape), "→", tuple(vectors.shape), "→", tuple(logits.shape))
        for i in (1, 6):
            print(f"\nPosition {i+1}, r (ID {tokens[0, i].item()}) after {word[:i]!r}")
            print("First four of 32 features:", [round(v, 3) for v in vectors[0, i, :4].tolist()])
            for c in "as":
                j = ids[c]
                print(f"  {c}  score {logits[0, i, j]:.3f}  chance {chances[0, i, j]:.2%}")
            print("Actual next letter in this example:", word[i+1])
        assert vectors.shape == (1, 8, 32) and logits.shape == (1, 8, 65)
        torch.testing.assert_close(vectors[0, 1], vectors[0, 6])
        torch.testing.assert_close(logits[0, 1], logits[0, 6])
        torch.testing.assert_close(chances.sum(-1), torch.ones_like(tokens, dtype=torch.float))
        print("\nBoth r positions have the same 32 features and the same 65 scores.")


if __name__ == "__main__":
    main()
