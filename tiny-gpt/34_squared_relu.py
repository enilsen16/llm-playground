# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Part 34. ReLU, squared ReLU and SwiGLU in a grouped-query GPT."""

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
# Keep the Part 33 grouped-query model fixed outside the feed-forward layers.
RUNS = {name: (64, 128, 3, 0.0, 2, name) for name in ("relu", "squared", "swiglu")}
SPAN, BATCH = 64, 32


def tiny_shakespeare():
    path = Path(__file__).with_name("input.txt")
    if not path.exists():
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


class SquaredReLU(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


@torch.no_grad()
def activation_example():
    x = torch.tensor([-2., 0., 0.5, 1., 2.])
    ordinary = F.relu(x)
    squared = SquaredReLU()(x)
    torch.testing.assert_close(squared, torch.tensor([0., 0., 0.25, 1., 4.]))
    print("One feature, before the output projection")
    for v, r, sq in zip(x, ordinary, squared):
        print(f"Input {v:4.1f}    ReLU {r:.2f}    squared ReLU {sq:.2f}")


class SwiGLU(nn.Module):
    def __init__(self, baseline):
        super().__init__()
        up, _, down = baseline
        width = up.in_features
        # Three projections instead of two. Match the budget by narrowing.
        hidden = round(2 * up.out_features / 3)
        self.value = nn.Linear(width, hidden)
        self.gate = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)
        with torch.no_grad():
            self.value.weight.copy_(up.weight[:hidden])
            self.value.bias.copy_(up.bias[:hidden])
            self.down.weight.copy_(down.weight[:, :hidden])
            self.down.bias.copy_(down.bias)

    def forward(self, x):
        return self.down(self.value(x) * F.silu(self.gate(x)))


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
        self.heads = self.groups = heads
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

    @torch.no_grad()
    def group_kv(self, groups):
        # Called once before training. Use the first K,V pair in each group
        # to preserve the initial scale of the baseline's random weights.
        if groups < 1 or self.heads % groups:
            raise ValueError("KV heads must divide the query head count")
        self.groups = groups
        if groups == self.heads:
            return
        for name in ("key", "value"):
            old = getattr(self, name)
            width = old.in_features
            layer = nn.Linear(width, width * groups // self.heads, bias=False)
            rows = old.weight.view(groups, self.heads // groups, -1, width)
            layer.weight.copy_(rows[:, 0].reshape_as(layer.weight))
            setattr(self, name, layer)

    def forward(self, x, cache=None):
        b, t, width = x.shape
        size = width // self.heads
        start = 0 if not cache else cache[0].size(2)
        end = start + t
        if end > self.allowed.size(0):
            raise ValueError("Context full. Rebuild the cache for a new window.")

        def split(layer):
            return layer(x).view(b, t, -1, size).transpose(1, 2)

        q = self.rotary(split(self.query), start)
        k = self.rotary(split(self.key), start)
        v = split(self.value)
        if cache is not None:
            if cache:
                k = torch.cat((cache[0], k), dim=2)
                v = torch.cat((cache[1], v), dim=2)
            cache[:] = [k, v]

        # Only expand for the math. The cache above keeps the smaller tensors.
        copies = self.heads // self.groups
        if copies > 1:
            k = k.repeat_interleave(copies, dim=1)
            v = v.repeat_interleave(copies, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(size)
        shares = scores.masked_fill(~self.allowed[start:end, :end], -torch.inf).softmax(-1)
        combined = (self.drop_shares(shares) @ v).transpose(1, 2).reshape(b, t, width)
        out = self.drop_output(self.mix(combined))
        return out


class Block(nn.Module):
    def __init__(self, length, width, rate):
        super().__init__()
        self.before_attention = nn.RMSNorm(width, eps=1e-5)
        self.before_ff = nn.RMSNorm(width, eps=1e-5)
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

    def forward(self, x, cache=None):
        # The skip path carries x unchanged to each addition.
        x = x + self.attention(self.before_attention(x), cache)
        return x + self.drop_ff(self.ff(self.before_ff(x)))


class Model(nn.Module):
    def __init__(self, vocab, length, width, depth, rate, groups, activation):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.readout = nn.Linear(width, vocab)
        # Preserve the Part 26 initialization.
        with torch.random.fork_rng(devices=[]):
            # Match the random draws in Part 30 without keeping a position table.
            _ = nn.Embedding(length, width)
            self.blocks = nn.Sequential(*(Block(length, width, rate) for _ in range(depth)))
            for block in self.blocks:
                block.widen(width)
            if activation == "swiglu":
                for block in self.blocks:
                    block.ff = SwiGLU(block.ff)
            elif activation == "squared":
                for block in self.blocks:
                    block.ff[1] = SquaredReLU()
            elif activation != "relu":
                raise ValueError(f"Unknown activation: {activation}")
            # Grouping copies existing rows, so random draws for the gate
            # do not alter the initial keys and values.
            for block in self.blocks:
                block.attention.group_kv(groups)
        self.before_readout = nn.RMSNorm(width, eps=1e-5)

    def forward(self, ids, cache=None):
        x = self.token(ids)
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else cache[i])
        return self.readout(self.before_readout(x))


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
    block = model.blocks[0]
    x = model.token(ids)
    mid = x + block.attention(block.before_attention(x))
    inputs = block.before_ff(mid)
    ff = block.ff
    if isinstance(ff, SwiGLU):
        pre = ff.value(inputs)
        active = pre * F.silu(ff.gate(inputs))
        update = ff.down(active)
    else:
        pre = ff[0](inputs)
        active = ff[1](pre)
        update = ff[2](active)
    torch.testing.assert_close(mid + update, block(x))
    raw = pre[0, -1]
    print(f"Block 1, final s in trainers: {raw.numel()} features,"
          f" {(active[0,-1] == 0).sum().item()} zero outputs")
    # Real inputs closest to the three examples, before mixing features.
    for target in (-2., 0.5, 2.):
        j = (raw - target).abs().argmin()
        print(f"Feature {j+1}: input {raw[j]:+.4f}, output {active[0,-1,j]:+.4f}")

    # Compare a 63-token prefill plus a cached decode step with a full pass.
    seq = ids[:1].repeat(1, 8)
    cache = [[] for _ in model.blocks]
    prefix = model(seq[:, :-1], cache)
    last = model(seq[:, -1:], cache)
    torch.testing.assert_close(torch.cat((prefix, last), 1), model(seq), atol=1e-4, rtol=1e-4)
    nbytes = sum(t.numel() * t.element_size() for pair in cache for t in pair)
    assert nbytes == 2 * len(model.blocks) * block.attention.groups * 64 * 32 * 4
    print(f"One 64-character sequence: {nbytes // 1024} KiB KV cache, cached logits verified")
    return probs.tolist()


def train(name, args, data, alphabet, device):
    config = RUNS[name]
    length, width, depth, rate, groups, activation = config
    torch.manual_seed(args.seed)
    model = Model(len(alphabet), *config).to(device)
    count = sum(p.numel() for p in model.parameters())
    assert count == (560703 if activation == "swiglu" else 560577)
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
    path = Path(__file__).with_name(f"activation-{name}-{args.seed}-{args.steps}.pt")
    torch.save(dict(config=config, alphabet=alphabet, weights=model.state_dict(),
                    history=history, seed=args.seed, samples=samples, probabilities=probs), path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Only run the activation example")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    parser.add_argument("--load", type=Path, help="Replay a saved model without training")
    parser.add_argument("--prompt", help="Generate from your own characters with --load")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.example:
        activation_example()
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
    activation_example()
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
