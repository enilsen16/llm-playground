# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Part 27. Trace dropout on a fixed update, then compare training with and without it."""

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
    def __init__(self, heads, rate):
        super().__init__()
        self.heads = heads
        self.drop_shares = nn.Dropout(rate)
        self.drop_output = nn.Dropout(rate)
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
        combined = (self.drop_shares(shares) @ v).transpose(1, 2).reshape(b, t, width)
        return combined

    def forward(self, x):
        return self.drop_output(self.mix(self.head_outputs(x)))


class Block(nn.Module):
    def __init__(self, rate):
        super().__init__()
        self.before_attention = nn.LayerNorm(WIDTH)
        self.before_ff = nn.LayerNorm(WIDTH)
        self.attention = Attention(4, rate)
        self.drop_ff = nn.Dropout(rate)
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
        return x + self.drop_ff(self.ff(self.before_ff(x)))


class Model(nn.Module):
    def __init__(self, vocab, rate):
        super().__init__()
        self.token = nn.Embedding(vocab, WIDTH)
        self.readout = nn.Linear(WIDTH, vocab)
        # Preserve the Part 26 initialization.
        with torch.random.fork_rng(devices=[]):
            self.position = nn.Embedding(BLOCK, WIDTH)
            self.blocks = nn.Sequential(*(Block(rate) for _ in range(3)))
            for block in self.blocks:
                block.widen()
        self.before_readout = nn.LayerNorm(WIDTH)

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.size(1)))
        return self.readout(self.before_readout(self.blocks(x)))


def loss(model, rows):
    logits = model(rows[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten())


@torch.no_grad()
def validation(model, rows):
    was_training = model.training
    model.eval()
    try:
        return sum(loss(model, part).item() * len(part) for part in rows.split(512)) / len(rows)
    finally:
        model.train(was_training)


@torch.no_grad()
def inspect_model(model, alphabet, ids, seed):
    def encode(words):
        return torch.tensor([[ids[c] for c in word] for word in words])

    prompts = ["trainers", "brothers"]
    inputs = encode(prompts)
    model.eval()
    logits = model(inputs)
    torch.testing.assert_close(model(inputs), logits, rtol=0, atol=0)
    # A future edit must never change the scores at r in tr.
    torch.testing.assert_close(logits[0, :2], model(encode(["trouble!"]))[0, :2])
    torch.testing.assert_close(logits[:, :2], model(inputs[:, :2]))
    for index in (1, 7):
        probs = logits[:, index].softmax(-1)
        pair = f"{prompts[0][:index+1]} vs {prompts[1][:index+1]}"
        print(f"Chance of a space after {pair}:"
              f" {probs[0, ids[' ']]:.2%} vs {probs[1, ids[' ']]:.2%}")

    # Freeze the same 32 updates so only this one dropout mask changes.
    block = model.blocks[0]
    x = model.token(inputs) + model.position(torch.arange(BLOCK))
    stream = x + block.attention(block.before_attention(x))
    updates = block.ff(block.before_ff(stream))
    torch.testing.assert_close(block(x), stream + updates)
    raw = updates[0, 1]  # first r of trainers
    drop = block.drop_ff
    print("Block 1, first r in trainers. One fixed feed-forward update:")
    print("Before dropout:", [round(v, 5) for v in raw.tolist()])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for label, training in [("Pass A", True), ("Pass B", True), ("Evaluation", False)]:
            drop.train(training)
            result = drop(raw)
            if training:
                expected = torch.where(result == 0, 0., raw / (1 - drop.p))
                torch.testing.assert_close(result, expected)
            if not training or drop.p == 0:
                torch.testing.assert_close(result, raw, rtol=0, atol=0)
            removed = (raw != 0) & (result == 0)
            torch.testing.assert_close((stream[0, 1] + result)[removed], stream[0, 1][removed])
            mask = "".join("x" if v else "." for v in removed.tolist())
            print(f"{label}: {mask}  {removed.sum()} of {WIDTH} zeroed")
            print("After dropout:", [round(v, 5) for v in result.tolist()])
    assert not any(module.training for module in model.modules())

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
    for rate in (0.0, 0.2):
        torch.manual_seed(args.seed)
        model = Model(len(ids), rate)
        assert sum(p.numel() for p in model.parameters()) == 42369
        # Dropout draws random numbers. Give the training passages their own
        # generator, starting at the same point as in Part 26.
        sampler = torch.Generator().set_state(torch.get_rng_state())
        torch.manual_seed(args.seed + 1)
        print(f"\nThree blocks, 42,369 parameters, dropout {rate:.0%}")
        model.eval()
        with torch.no_grad():
            initial = model(held_out[:BATCH, :-1])
            if rate == 0:
                reference = initial
            else:
                torch.testing.assert_close(initial, reference, rtol=0, atol=0)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        elapsed = 0
        for step in range(1, 2001):
            start = perf_counter()
            starts = torch.randint(len(train) - BLOCK, (BATCH, 1), generator=sampler)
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
                assert model.training and model.blocks[0].drop_ff.training
        # Grade both sets with dropout off, using the same number of targets.
        train_rows = train.unfold(0, BLOCK + 1, BLOCK)[:len(held_out)]
        print(f"Training excerpt loss in evaluation mode: {validation(model, train_rows):.4f}")
        if rate == 0:
            final_sampler = sampler.get_state()
        else:
            assert torch.equal(sampler.get_state(), final_sampler)
        inspect_model(model, alphabet, ids, args.seed)
    if sys.platform in ("darwin", "linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"\nProcess peak across all runs: {peak / (2**20 if sys.platform == 'darwin' else 1024):.1f} MiB")


if __name__ == "__main__":
    main()
