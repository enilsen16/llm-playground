# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Stack the Part 22 blocks. Change only the two residual additions in each block."""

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


def trace_addition():
    # One number stands in for one coordinate of a residual stream.
    x = torch.tensor(8., requires_grad=True)
    direct = x.clone()
    update = x / 2
    result = direct + update
    direct.retain_grad()
    update.retain_grad()
    result.backward(torch.tensor(6.))  # Example gradient arriving from later layers.
    print(f"Forward: {direct.item():g} + {update.item():g} = {result.item():g}")
    print(f"Backward: 6 at the sum gives {direct.grad.item():g} at the direct input"
          f" and {update.grad.item():g} at the update.")
    print(f"At the original input: 6 direct + 3 through the half = {x.grad.item():g}")
    assert direct.grad == update.grad == 6 and x.grad == 9


class Block(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.attention = Attention(4)
        self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU())
        self.residual = residual

    def forward(self, x):
        if not self.residual:
            return self.ff(self.attention(x))
        x = x + self.attention(x)
        return x + self.ff(x)


class Model(nn.Module):
    def __init__(self, vocab, depth, residual):
        super().__init__()
        self.token = nn.Embedding(vocab, WIDTH)
        self.readout = nn.Linear(WIDTH, vocab)
        # Preserve the Part 22 training batches regardless of depth.
        with torch.random.fork_rng(devices=[]):
            self.position = nn.Embedding(BLOCK, WIDTH)
            self.blocks = nn.Sequential(*(Block(residual) for _ in range(depth)))

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.size(1)))
        return self.readout(self.blocks(x))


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

    # Trace a single coordinate at the first r in trainers.
    x = model.token(inputs) + model.position(torch.arange(BLOCK))
    for i, block in enumerate(model.blocks, 1):
        if block.residual:
            attention = block.attention(x)
            ff = block.ff(x + attention)
            result = block(x)
            torch.testing.assert_close(result, x + attention + ff)
            print(f"Block {i}: {x[0,1,0]:.4f} + ({attention[0,1,0]:.4f})"
                  f" + ({ff[0,1,0]:.4f}) = {result[0,1,0]:.4f}")
            x = result
        else:
            x = block(x)
    torch.testing.assert_close(model.readout(x), logits)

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
    trace_addition()
    text = tiny_shakespeare()
    alphabet = sorted(set(text))
    ids = {c: i for i, c in enumerate(alphabet)}
    data = torch.tensor([ids[c] for c in text])
    cut = len(data) * 9 // 10
    train = data[:cut]
    held_out = data[cut:].unfold(0, BLOCK + 1, BLOCK)
    print(f"{platform.machine()} CPU, one thread, seed {args.seed}, temperature 1")
    print(f"{len(alphabet)} characters, {len(held_out)*BLOCK:,} held-out targets")
    for depth, residual in [(1, False), (3, False), (3, True)]:
        torch.manual_seed(args.seed)
        model = Model(len(ids), depth, residual)
        count = sum(p.numel() for p in model.parameters())
        base = 2 * len(ids) * WIDTH + len(ids) + BLOCK * WIDTH
        assert count == base + depth * (4 * WIDTH**2 + WIDTH)
        print(f"\nBlocks: {depth}, residual connections: {residual}, {count:,} parameters")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        elapsed = 0
        for step in range(1, 2001):
            start = perf_counter()
            starts = torch.randint(len(train) - BLOCK, (BATCH, 1))
            rows = train[starts + torch.arange(BLOCK + 1)]
            error = loss(model, rows)
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            if step == 1:
                print(f"First batch token embedding gradient norm: {model.token.weight.grad.norm():.5g}")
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
