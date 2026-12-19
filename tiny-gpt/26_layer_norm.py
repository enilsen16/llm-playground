# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Part 26. Test LayerNorm at fixed depth, then compare one, three and six blocks."""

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

        with torch.random.fork_rng(devices=[]):
            self.mix = nn.Linear(WIDTH, WIDTH)
            nn.init.eye_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)

    def head_outputs(self, x):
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

    def forward(self, x):
        return self.mix(self.head_outputs(x))


def normalizer(enabled):
    return nn.LayerNorm(WIDTH) if enabled else nn.Identity()


class Block(nn.Module):
    def __init__(self, normalize):
        super().__init__()
        self.before_attention = normalizer(normalize)
        self.before_ff = normalizer(normalize)
        self.attention = Attention(4)
        self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU())

    @torch.no_grad()
    def widen(self):
        # Reproduce the Part 25 initialization for the wide feed-forward network.
        hidden = 4 * WIDTH
        up = nn.Linear(WIDTH, hidden)
        up.weight[:WIDTH].copy_(self.ff[0].weight)
        up.bias[:WIDTH].copy_(self.ff[0].bias)
        down = nn.Linear(hidden, WIDTH)
        nn.init.eye_(down.weight)
        nn.init.zeros_(down.bias)
        self.ff = nn.Sequential(up, nn.ReLU(), down)

    def forward(self, x):
        # The skip path carries x unchanged to each addition.
        x = x + self.attention(self.before_attention(x))
        return x + self.ff(self.before_ff(x))


class Model(nn.Module):
    def __init__(self, vocab, depth, normalize):
        super().__init__()
        self.token = nn.Embedding(vocab, WIDTH)
        self.readout = nn.Linear(WIDTH, vocab)
        # Keep the random training batches independent of the number of blocks.
        with torch.random.fork_rng(devices=[]):
            self.position = nn.Embedding(BLOCK, WIDTH)
            self.blocks = nn.Sequential(*(Block(normalize) for _ in range(depth)))
            for block in self.blocks:
                block.widen()
        self.before_readout = normalizer(normalize)

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.size(1)))
        return self.readout(self.before_readout(self.blocks(x)))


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

    # Follow the 32 numbers at the first r in trainers.
    x = model.token(inputs) + model.position(torch.arange(BLOCK))
    for number, block in enumerate(model.blocks, 1):
        view = block.before_attention(x)
        raw = x[0, 1]
        norm = block.before_attention
        if isinstance(norm, nn.LayerNorm):
            centered = raw - raw.mean()
            standard = centered / (centered.square().mean() + norm.eps).sqrt()
            torch.testing.assert_close(standard * norm.weight + norm.bias, view[0, 1])
            # Normalizing just this position must give exactly the same view.
            torch.testing.assert_close(norm(raw), view[0, 1])
            assert norm(torch.ones_like(raw)).isfinite().all()
            if number == 1:
                print(f"First r: mean {raw.mean():+.4f}, std {raw.std(correction=0):.4f}")
                print(f"First number {raw[0]:+.4f} -> centered {centered[0]:+.4f}"
                      f" -> standardized {standard[0]:+.4f} -> learned adjustment {view[0,1,0]:+.4f}")
        update = block.attention(view)
        stream = x + update
        print(f"Block {number}: std in stream {raw.std(correction=0):.4f},"
              f" attention input {view[0,1].std(correction=0):.4f}."
              f" Skip {raw[0]:+.4f} plus update {update[0,1,0]:+.4f} gives {stream[0,1,0]:+.4f}")
        result = stream + block.ff(block.before_ff(stream))
        torch.testing.assert_close(result, block(x))
        x = result
    torch.testing.assert_close(model.readout(model.before_readout(x)), logits)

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
    for depth, normalize in ((3, False), (1, True), (3, True), (6, True)):
        torch.manual_seed(args.seed)
        model = Model(len(ids), depth, normalize)
        count = sum(p.numel() for p in model.parameters())
        assert count == 4481 + 12480 * depth + int(normalize) * (2 * depth + 1) * 2 * WIDTH
        print(f"\n{depth} blocks, LayerNorm {normalize}, {count:,} parameters")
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
