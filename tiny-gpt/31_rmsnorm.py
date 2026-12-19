# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Part 31. Compare LayerNorm and RMSNorm in the same rotary character GPT."""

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
# Both models use RoPE. Only the seven normalization layers change.
RUNS = {name: (64, 128, 3, 0.0, name) for name in ("layer", "rms")}
SPAN, BATCH = 64, 32


def tiny_shakespeare():
    path = Path(__file__).with_name("input.txt")
    if not path.exists():
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def normalizer(width, mode):
    if mode == "layer":
        return nn.LayerNorm(width, eps=1e-5)
    if mode == "rms":
        return nn.RMSNorm(width, eps=1e-5)
    raise ValueError(f"Unknown normalization: {mode}")


@torch.no_grad()
def four_numbers():
    # One token with four numbers. Start before any learned adjustments.
    x = torch.tensor([1., 1., 7., 7.])
    examples = torch.stack([x, x * 10, x + 4, torch.zeros_like(x)])
    print("Four-number example (each row is a separate token):")
    for mode in RUNS:
        norm = normalizer(4, mode)
        out = norm(examples)
        values = examples
        if mode == "layer":
            values = examples - examples.mean(-1, keepdim=True)
        scale = (values.square().mean(-1, keepdim=True) + norm.eps).sqrt()
        torch.testing.assert_close(out, values / scale)
        torch.testing.assert_close(out[0], out[1])
        torch.testing.assert_close(out[-1], torch.zeros_like(x))
        for row, result in zip(examples, out):
            print(f"{mode:5} {row.tolist()} -> {[round(v, 3) for v in result.tolist()]}")


class Rotary(nn.Module):
    def __init__(self, length, size):
        super().__init__()
        assert size % 2 == 0
        speed = 10000.0 ** (-torch.arange(0, size, 2).float() / size)
        angle = torch.outer(torch.arange(length).float(), speed)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, x, start=0):
        # Each consecutive pair is an arrow. Turn it without changing its length.
        end = start + x.size(-2)
        c, s = self.cos[start:end], self.sin[start:end]
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, length, width, heads, rate):
        super().__init__()
        self.heads = heads
        self.rotary = Rotary(length, width // heads)
        self.drop_shares = nn.Dropout(rate)
        self.drop_output = nn.Dropout(rate)
        self.key = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.register_buffer("allowed", torch.ones(length, length, dtype=torch.bool).tril())

        with torch.random.fork_rng(devices=[]):
            self.mix = nn.Linear(width, width)
            nn.init.eye_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)

    def head_outputs(self, x):
        b, t, width = x.shape
        size = width // self.heads

        # Each group of output rows is a separate head reading all inputs.
        def split(layer):
            return layer(x).view(b, t, self.heads, size).transpose(1, 2)

        q, k, v = split(self.query), split(self.key), split(self.value)
        q, k = self.rotary(q), self.rotary(k)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(size)
        shares = scores.masked_fill(~self.allowed[:t, :t], -torch.inf).softmax(-1)
        # Put each position's results side by side, preserving the width.
        combined = (self.drop_shares(shares) @ v).transpose(1, 2).reshape(b, t, width)
        return combined

    def forward(self, x):
        return self.drop_output(self.mix(self.head_outputs(x)))


class Block(nn.Module):
    def __init__(self, length, width, rate, mode):
        super().__init__()
        self.before_attention = normalizer(width, mode)
        self.before_ff = normalizer(width, mode)
        self.attention = Attention(length, width, 4, rate)
        self.drop_ff = nn.Dropout(rate)
        self.ff = nn.Sequential(nn.Linear(width, width), nn.ReLU())

    @torch.no_grad()
    def widen(self, width):
        # Reproduce the Part 25 initialization for the wide feed-forward network.
        hidden = 4 * width
        up = nn.Linear(width, hidden)
        up.weight[:width].copy_(self.ff[0].weight)
        up.bias[:width].copy_(self.ff[0].bias)
        down = nn.Linear(hidden, width)
        nn.init.eye_(down.weight)
        nn.init.zeros_(down.bias)
        self.ff = nn.Sequential(up, nn.ReLU(), down)

    def forward(self, x):
        # The skip path carries x unchanged to each addition.
        x = x + self.attention(self.before_attention(x))
        return x + self.drop_ff(self.ff(self.before_ff(x)))


class Model(nn.Module):
    def __init__(self, vocab, length, width, depth, rate, mode):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.readout = nn.Linear(width, vocab)
        # Preserve the Part 26 initialization.
        with torch.random.fork_rng(devices=[]):
            # Match the random draws in Part 30 without keeping a position table.
            _ = nn.Embedding(length, width)
            self.blocks = nn.Sequential(*(Block(length, width, rate, mode) for _ in range(depth)))
            for block in self.blocks:
                block.widen(width)
        self.before_readout = normalizer(width, mode)

    def forward(self, ids):
        return self.readout(self.before_readout(self.blocks(self.token(ids))))


def loss(model, rows):
    logits = model(rows[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten())


@torch.no_grad()
def grade(model, rows):
    model.eval()
    total = sum(loss(model, part) * len(part) for part in rows.split(128))
    model.train()
    return (total / len(rows)).item()


@torch.no_grad()
def sample(model, alphabet, length, seed, prompts, size):
    # Use the CPU for identical sampling and one-character generation timing.
    model.cpu().eval()
    results = {}
    for prompt in prompts:
        ids = torch.tensor([[alphabet.index(c) for c in prompt]])
        gen = torch.Generator().manual_seed(seed)
        start = perf_counter()
        for _ in range(size):
            probs = model(ids[:, -length:])[:, -1].softmax(-1)
            pick = torch.multinomial(probs, 1, generator=gen)
            ids = torch.cat((ids, pick), dim=1)
        speed = size / (perf_counter() - start)
        continuation = "".join(alphabet[i] for i in ids[0, len(prompt):])
        results[prompt] = continuation
        print(f"{prompt!r} + {continuation!r} ({speed:,.0f} chars/s)", flush=True)
    return results


@torch.no_grad()
def trace(model, alphabet):
    model.cpu().eval()
    ids = torch.tensor([[alphabet.index(c) for c in p] for p in ("trainers", "brothers")])
    logits = model(ids)
    torch.testing.assert_close(logits[:, :2], model(ids[:, :2]), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(logits[:1], model(ids[:1]), rtol=1e-4, atol=1e-4)
    probs = logits[:, -1].softmax(-1)
    for p, row in zip(("trainers", "brothers"), probs):
        print(f"{p}: space {row[alphabet.index(' ')]:.2%},"
              f" top {alphabet[row.argmax().item()]!r} {row.max():.2%}")
    x = model.token(ids)
    # Inspect all 128 features at the last s of trainers before attention.
    norm = model.blocks[0].before_attention
    raw = x[0, -1]
    values = raw - raw.mean() if isinstance(norm, nn.LayerNorm) else raw
    base = values / (values.square().mean() + norm.eps).sqrt()
    adjusted = base * norm.weight
    if isinstance(norm, nn.LayerNorm):
        adjusted = adjusted + norm.bias
    torch.testing.assert_close(adjusted, norm(x)[0, -1])
    print(f"Final s in trainers: input mean {raw.mean():+.4f},"
          f" mean after rescaling {base.mean():+.4f},"
          f" after learned adjustments {adjusted.mean():+.4f}")
    for i, block in enumerate(model.blocks, 1):
        attention = block.attention(block.before_attention(x))
        mid = x + attention
        ff = block.ff(block.before_ff(mid))
        x = mid + ff
        print(f"Block {i}, final s in trainers, vector lengths:"
              f" attention update {attention[0,-1].norm():.2f},"
              f" FF update {ff[0,-1].norm():.2f}, stream {x[0,-1].norm():.2f}")
    torch.testing.assert_close(model.readout(model.before_readout(x)), logits)
    return probs.tolist()


def train(name, args, data, alphabet, device):
    config = RUNS[name]
    length, width, depth, rate, mode = config
    torch.manual_seed(args.seed)
    model = Model(len(alphabet), *config).to(device)
    count = sum(p.numel() for p in model.parameters())
    assert count == (610625 if mode == "layer" else 609729)
    print(f"\n{name}: {count:,} parameters, context {length}, width {width},"
          f" {depth} blocks, dropout {rate:.0%}", flush=True)
    cut = len(data) * 9 // 10
    held = data[cut:].unfold(0, SPAN + 1, SPAN)
    # Generate the same minibatches regardless of model size or dropout masks.
    gen = torch.Generator().manual_seed(args.seed)
    starts = torch.randint(cut - SPAN, (args.steps, BATCH, 1), generator=gen)
    batches = data[starts + torch.arange(SPAN + 1)]
    held = held.to(device)
    batches = batches.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    history = []
    seconds = 0
    sync()
    start = perf_counter()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        error = loss(model, batches[step - 1])
        error.backward()
        optimizer.step()
        if step == 1 or step % 500 == 0 or step == args.steps:
            sync()
            seconds += perf_counter() - start
            val = grade(model, held)
            assert math.isfinite(val)
            speed = step * SPAN * BATCH / seconds
            mb = torch.mps.current_allocated_memory() / 2**20 if device == "mps" else 0
            print(f"{step:5} batch {error.item():.4f} validation {val:.4f}"
                  f"  {seconds:.2f}s  {speed:,.0f} targets/s  live MPS {mb:.1f} MiB", flush=True)
            history.append((step, val, seconds))
            sync()
            start = perf_counter()
    probs = trace(model, alphabet)
    samples = sample(model, alphabet, length, args.seed, ["\n", "trainers", "brothers"], 240)
    path = Path(__file__).with_name(f"norm-{name}-{args.seed}-{args.steps}.pt")
    torch.save(dict(config=config, alphabet=alphabet, weights=model.state_dict(),
                    history=history, seed=args.seed, samples=samples, probabilities=probs), path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Only run the four-number example")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    parser.add_argument("--load", type=Path, help="Replay a saved model without training")
    parser.add_argument("--prompt", help="Generate from your own characters with --load")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.example:
        four_numbers()
        return
    if args.load:
        saved = torch.load(args.load, map_location="cpu", weights_only=True)
        alphabet = saved["alphabet"]
        model = Model(len(alphabet), *saved["config"])
        model.load_state_dict(saved["weights"])
        trace(model, alphabet)
        if args.prompt is not None and (not args.prompt or set(args.prompt) - set(alphabet)):
            parser.error("Use a nonempty prompt from the training alphabet.")
        prompts = [args.prompt] if args.prompt else list(saved["samples"])
        result = sample(model, alphabet, saved["config"][0], saved["seed"], prompts, 240)
        if args.prompt is None:
            print("Exact sample replay:", result == saved["samples"])
        return
    if args.steps < 1 or args.prompt is not None:
        parser.error("Use positive steps. A custom prompt requires --load.")
    four_numbers()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    text = tiny_shakespeare()
    alphabet = "".join(sorted(set(text)))
    ids = {c: i for i, c in enumerate(alphabet)}
    data = torch.tensor([ids[c] for c in text])
    print(f"Training on {device}, {platform.machine()}, PyTorch {torch.__version__},"
          f" seed {args.seed}, {args.steps * SPAN * BATCH:,} targets per run, temperature 1")
    for name in args.runs:
        train(name, args, data, alphabet, device)
    if sys.platform in ("darwin", "linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"Process peak: {peak / (2**20 if sys.platform == 'darwin' else 1024):.1f} MiB")


if __name__ == "__main__":
    main()
