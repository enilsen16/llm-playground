# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Train a character bigram model and watch one row of its table change."""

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


@torch.no_grad()
def generate(model, alphabet):
    rng = torch.Generator().manual_seed(1337)
    tokens = torch.zeros((1, 1), dtype=torch.long)  # Start with a newline.
    for _ in range(100):
        logits = model(tokens)[:, -1, :]
        pick = torch.multinomial(logits.softmax(-1), 1, generator=rng)
        tokens = torch.cat((tokens, pick), dim=1)
    return "".join(alphabet[i] for i in tokens[0].tolist())


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1337)
    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    ids = {char: i for i, char in enumerate(alphabet)}
    data = torch.tensor([ids[c] for c in text])
    split = len(data) * 9 // 10
    train, validation = data[:split], data[split:]
    size = len(alphabet)
    model = torch.nn.Embedding(size, size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    def loss(inputs, targets):
        logits = model(inputs)
        return torch.nn.functional.cross_entropy(logits.reshape(-1, size), targets.flatten())

    @torch.no_grad()
    def report(step):
        # Grade on the same unseen text each time. No updates here.
        held_out = loss(validation[:-1], validation[1:])
        row = model.weight[ids["t"]]
        h = ids["h"]
        print(f"{step:6,}   {held_out.item():15.4f}   {row[h].item():11.3f}   {row.softmax(0)[h].item():12.2%}")

    print("Before training", generate(model, alphabet))
    print("\n  Step   Validation loss   t → h score   P(h after t)")
    report(0)
    for step in range(1, 10_001):
        # 32 chunks, each with 8 inputs and the 8 answers one place ahead.
        starts = torch.randint(len(train) - 8, (32, 1))
        positions = starts + torch.arange(8)
        batch_loss = loss(train[positions], train[positions + 1])
        optimizer.zero_grad(set_to_none=True)
        batch_loss.backward()
        optimizer.step()
        if step in (1, 100, 500, 1000, 2000, 5000, 10_000):
            report(step)

    print("\nAfter training (same prompt, temperature and seed)", generate(model, alphabet))


if __name__ == "__main__":
    main()
