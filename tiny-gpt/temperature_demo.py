# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Train one tiny bigram table, freeze it, and sample one position repeatedly.

Try uv run tiny-gpt/temperature_demo.py --seed 42 to change only the draws.
"""

import argparse
from pathlib import Path
from urllib.request import urlopen

import torch
from torch.nn import functional as F

SOURCE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)
TEMPERATURES = (0.5, 1.0, 2.0)
DRAWS = 10_000


def tiny_shakespeare():
    path = Path(__file__).with_name("input.txt")
    if not path.exists():
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def train_bigram(text, alphabet):
    torch.manual_seed(1337)
    ids = {c: i for i, c in enumerate(alphabet)}
    train = torch.tensor([ids[c] for c in text[: len(text) * 9 // 10]])
    model = torch.nn.Embedding(len(alphabet), len(alphabet))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    for _ in range(600):
        i = torch.randint(len(train) - 1, (1024,))
        loss = F.cross_entropy(model(train[i]), train[i + 1])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval().requires_grad_(False)


def probabilities(logits, temperature):
    # Division makes a new tensor. The original model scores stay intact.
    return torch.softmax(logits / temperature, dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after", default="W", help="One character to look up")
    parser.add_argument("--seed", type=int, default=7, help="Sampling seed only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    if args.after not in alphabet:
        parser.error("--after needs one character from Tiny Shakespeare")

    model = train_bigram(text, alphabet)
    weights_before = model.weight.clone()
    logits = model(torch.tensor(alphabet.index(args.after)))
    scores_before = logits.clone()
    top = logits.topk(3).indices.tolist()
    print(f"One lookup after {args.after!r} | {model.weight.numel():,} frozen weights")
    print("Raw scores:", ", ".join(f"{alphabet[i]!r} {logits[i]:.3f}" for i in top))
    print("\nBefore sampling (probabilities across the full vocabulary)")
    print("Temperature " + "".join(f"{alphabet[i]!r:>10}" for i in top) + "    Others")
    odds = {}
    for temp in TEMPERATURES:
        p = probabilities(logits, temp)
        odds[temp] = p
        others = 1 - p[top].sum().item()
        print(f"{temp:>11.1f} " + "".join(f"{p[i]:>10.2%}" for i in top) + f"{others:>10.2%}")

    print(f"\n{DRAWS:,} independent picks per setting, always after {args.after!r}")
    print(f"Temperature   Times we picked {alphabet[top[0]]!r}   First 10 picks")
    for temp, p in odds.items():
        # Replay the same random stream for each temperature.
        rng = torch.Generator().manual_seed(args.seed)
        picks = torch.multinomial(p, DRAWS, replacement=True, generator=rng)
        hits = (picks == top[0]).sum().item()
        first = [alphabet[i] for i in picks[:10].tolist()]
        print(f"{temp:>11.1f} {hits:>10,} ({hits/DRAWS:>6.2%})   {first}")

    assert torch.equal(model.weight, weights_before)
    assert torch.equal(logits, scores_before)
    print(f"\nVerified all {model.weight.numel():,} weights and {logits.numel()} raw scores stayed identical.")


if __name__ == "__main__":
    main()
