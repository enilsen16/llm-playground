# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Follow a single character through the bigram model and a separate attention example."""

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

def bigram():
    torch.manual_seed(1337)
    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    ids = {c: i for i, c in enumerate(alphabet)}
    data = torch.tensor([ids[c] for c in text])
    split = len(data) * 9 // 10
    train, validation = data[:split], data[split:]
    start = text.index("trained up", 0, split)
    print("1. Text and tokens")
    print(f"{len(text):,} characters, {len(ids)} unique. First 90% train, last 10% validate.")
    print("First chunk:", repr(text[start:start+8]), "→", train[start:start+8].tolist())
    print("Answer key: ", repr(text[start+1:start+9]), "→", train[start+1:start+9].tolist())

    # Replay the baseline from 07_training.py. Put the example in the last batch.
    model = torch.nn.Embedding(len(ids), len(ids))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    r, a = ids["r"], ids["a"]
    print("\n2. Training")
    for step in range(1, 10_001):
        starts = torch.randint(len(train) - 8, (32, 1))
        if step == 10_000:
            starts[0] = start
        positions = starts + torch.arange(8)
        inputs, targets = train[positions], train[positions + 1]
        scores = model(inputs)
        penalties = torch.nn.functional.cross_entropy(
            scores.flatten(0, 1), targets.flatten(), reduction="none"
        )
        loss = penalties.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 10_000:
            row = scores[0, 1].detach()
            assert inputs[0, 1] == r and targets[0, 1] == a
            print("Last batch:", tuple(inputs.shape), "→", tuple(scores.shape))
            print(f"Row {r} for r. Score for a = {row[a]:.4f}. Chance = {row.softmax(0)[a]:.2%}.")
            print(f"Loss here = {penalties[1].item():.4f}. Mean of 256 losses = {loss.item():.4f}.")
            print(f"Backpropagation produced {model.weight.grad.numel():,} gradients.")
        optimizer.step()
    print(f"After AdamW, the r → a score is {model.weight[r, a].item():.4f}.")

    with torch.no_grad():
        print("\n3. Validation on held-out text")
        check = torch.nn.functional.cross_entropy(model(validation[:-1]), validation[1:])
        print(f"Loss = {check:.4f}. No weight update.")

        print("\n4. Generation from tr, with no answer key")
        context = torch.tensor([ids['t'], r])
        rng = torch.Generator().manual_seed(1337)
        for _ in range(4):
            chances = model(context)[-1].softmax(0)
            pick = torch.multinomial(chances, 1, generator=rng)
            prefix = "".join(alphabet[i] for i in context.tolist())
            char = alphabet[pick.item()]
            print(f"{prefix!r} uses row {context[-1].item()} → {char!r} ({chances[pick.item()]:.2%}) → {prefix+char!r}")
            context = torch.cat((context, pick))


def attention_example():
    print("\n5. Separate experiment. These features never enter the bigram table.")
    features = torch.tensor([[2., 6.], [4., 2.], [8., 4.]])  # t, r, a
    scores = torch.zeros(3, 3)
    future = torch.ones_like(scores, dtype=torch.bool).triu(1)
    shares = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    summaries = shares @ features
    print("At r, the shares for t, r, a are", shares[1].tolist())
    print("Summary at r:", summaries[1].tolist())
    torch.testing.assert_close(summaries[1], features[:2].mean(0))


if __name__ == "__main__":
    torch.set_num_threads(1)
    bigram()
    attention_example()
