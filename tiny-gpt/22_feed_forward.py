# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Compare four attention heads with and without a position-wise feed-forward layer."""

import argparse
import math
from pathlib import Path
import platform
import sys
from time import perf_counter
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F

SOURCE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)
BLOCK, WIDTH, BATCH = 8, 32, 32


def tiny_shakespeare():
    path = Path(__file__).with_name("input.txt")
    if not path.exists():
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


class Attention(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = heads
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.register_buffer("allowed", torch.ones(BLOCK, BLOCK, dtype=torch.bool).tril())

    def forward(self, x):
        b, t, width = x.shape
        size = width // self.heads

        # Each group of output rows is a separate head reading all 32 inputs.
        def split(layer):
            return layer(x).view(b, t, self.heads, size).transpose(1, 2)

        q, k, v = split(self.query), split(self.key), split(self.value)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(size)
        shares = scores.masked_fill(~self.allowed[:t, :t], -torch.inf).softmax(-1)
        # Put each position's results side by side, preserving all 32 numbers.
        combined = (shares @ v).transpose(1, 2).reshape(b, t, width)
        return combined


class Model(nn.Module):
    def __init__(self, vocab, use_ff):
        super().__init__()
        # Match Part 14's initial weights and random batch sequence.
        self.token = nn.Embedding(vocab, WIDTH)
        self.readout = nn.Linear(WIDTH, vocab)
        with torch.random.fork_rng(devices=[]):
            self.position = nn.Embedding(BLOCK, WIDTH)
            self.attention = Attention(4)
            # The same small network is applied independently to every position.
            self.ff = (nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU())
                       if use_ff else nn.Identity())

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.size(1)))
        gathered = self.attention(x)
        return self.readout(self.ff(gathered))


def loss(model, rows):
    logits = model(rows[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten())


@torch.no_grad()
def validation(model, rows):
    return sum(loss(model, part).item() * len(part) for part in rows.split(512)) / len(rows)


@torch.no_grad()
def inspect_model(model, alphabet, ids, seed):
    def encode(words):
        return torch.tensor([[ids[c] for c in word] for word in words])

    prompts = ["trainers", "brothers"]
    inputs = encode(prompts)
    logits = model(inputs)
    # A future edit must never change the scores at r in tr.
    torch.testing.assert_close(logits[0, :2], model(encode(["trouble!"]))[0, :2])
    torch.testing.assert_close(logits[:, :2], model(inputs[:, :2]))
    for index in (1, 7):
        probs = logits[:, index].softmax(-1)
        pair = f"{prompts[0][:index+1]} vs {prompts[1][:index+1]}"
        print(f"Chance of a space after {pair}:"
              f" {probs[0, ids[' ']]:.2%} vs {probs[1, ids[' ']]:.2%}")
        assert not torch.allclose(probs[0], probs[1])

    if isinstance(model.ff, nn.Sequential):
        x = model.token(inputs) + model.position(torch.arange(BLOCK))
        gathered = model.attention(x)
        processed = model.ff(gathered)
        torch.testing.assert_close(logits, model.readout(processed))
        # Compare running the same network on one position vs the whole batch.
        torch.testing.assert_close(processed[0, 1], model.ff(gathered[0, 1]))
        # Change one letter before attention and trace its effect on the next one.
        other = x.clone()
        other[0, 0] = model.token.weight[ids["d"]] + model.position.weight[0]
        torch.testing.assert_close(x[0, 1:], other[0, 1:])
        alternative = model.attention(other)
        assert not torch.allclose(gathered[0, 1], alternative[0, 1])
        # Instead change only the first vector AFTER attention.
        edited = gathered.clone()
        edited[0, 0] = alternative[0, 0]
        altered = model.ff(edited)
        assert not torch.allclose(processed[0, 0], altered[0, 0])
        torch.testing.assert_close(processed[0, 1:], altered[0, 1:])
        torch.testing.assert_close(processed[1], altered[1])
        print("Change trainers to drainers BEFORE attention: the next r receives different numbers.")
        print("Edit only slot 1 AFTER attention: the feed-forward output at r stays fixed.")
        raw = model.ff[0](gathered[0, 1])
        print("At the first r in trainers, first eight numbers before and after ReLU:")
        for label, vector in [("Linear", raw), ("ReLU", processed[0, 1])]:
            print(f"{label:6}", " ".join(f"{v:7.3f}" for v in vector[:8]))
        print("Positive outputs per position in trainers:", (processed[0] > 0).sum(-1).tolist())

    # Restart the same sampling stream for each model and prompt.
    for prompt in ["\n", *prompts]:
        generator = torch.Generator().manual_seed(seed)
        context = encode([prompt])
        start = perf_counter()
        for _ in range(120):
            probs = model(context[:, -BLOCK:])[:, -1].softmax(-1)
            pick = torch.multinomial(probs, 1, generator=generator)
            context = torch.cat((context, pick), dim=1)
        speed = 120 / (perf_counter() - start)
        text = "".join(alphabet[i] for i in context[0, len(prompt):])
        print(f"{prompt!r} + {text!r} ({speed:,.0f} chars/s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    torch.set_num_threads(1)
    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    ids = {c: i for i, c in enumerate(alphabet)}
    data = torch.tensor([ids[c] for c in text])
    cut = len(data) * 9 // 10
    train = data[:cut]
    held_out = data[cut:].unfold(0, BLOCK + 1, BLOCK)
    print(f"{platform.machine()} CPU, one thread, seed {args.seed}, temperature 1")
    print(f"{len(alphabet)} characters, {len(held_out)*BLOCK:,} held-out targets")
    for use_ff in (False, True):
        torch.manual_seed(args.seed)
        model = Model(len(ids), use_ff)
        count = sum(p.numel() for p in model.parameters())
        base = 2 * len(ids) * WIDTH + len(ids) + BLOCK * WIDTH
        assert count == base + 3 * WIDTH**2 + (WIDTH**2 + WIDTH if use_ff else 0)
        print(f"\nFour heads, feed-forward: {use_ff}, {count:,} parameters")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        elapsed = 0
        for step in range(1, 2001):
            start = perf_counter()
            starts = torch.randint(len(train) - BLOCK, (BATCH, 1))
            rows = train[starts + torch.arange(BLOCK + 1)]
            error = loss(model, rows)
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            optimizer.step()
            elapsed += perf_counter() - start
            if step in (1, 500, 1000, 2000):
                print(f"{step:4}  batch loss {error.item():.4f}  validation {validation(model, held_out):.4f}"
                      f"  {elapsed:.2f}s  {step*BATCH*BLOCK/elapsed:,.0f} targets/s", flush=True)
        inspect_model(model, alphabet, ids, args.seed)
    if sys.platform in ("darwin", "linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"\nProcess peak across all runs: {peak / (2**20 if sys.platform == 'darwin' else 1024):.1f} MiB")


if __name__ == "__main__":
    main()
