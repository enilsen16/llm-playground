# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Time matched Part 23 training steps on CPU and Apple Metal (MPS)."""

import argparse
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F

SOURCE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)
WIDTH, BATCH = 32, 32
WARMUP, REPEATS, STEPS = 10, 5, 20


def tiny_shakespeare():
    path = Path(__file__).with_name("input.txt")
    if not path.exists():
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


class Attention(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.heads = 4
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.register_buffer("allowed", torch.ones(length, length, dtype=torch.bool).tril())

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


class Block(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.attention = Attention(length)
        self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU())

    def forward(self, x):
        x = x + self.attention(x)
        return x + self.ff(x)


class Model(nn.Module):
    def __init__(self, vocab, length):
        super().__init__()
        self.token = nn.Embedding(vocab, WIDTH)
        self.readout = nn.Linear(WIDTH, vocab)
        # Preserve the Part 22 training batches regardless of depth.
        with torch.random.fork_rng(devices=[]):
            self.position = nn.Embedding(length, WIDTH)
            self.blocks = nn.Sequential(*(Block(length) for _ in range(3)))

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        return self.readout(self.blocks(x))


def loss(model, rows):
    logits = model(rows[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten())


def measure(model, batches, held_out, device, threads):
    torch.set_num_threads(threads)
    model = model.to(device)
    batches = batches.to(device).unbind()
    held_out = held_out.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    def train(rows):
        optimizer.zero_grad(set_to_none=True)
        error = loss(model, rows)
        error.backward()
        optimizer.step()
        return error

    def wait():
        # The CPU can queue GPU work before the GPU has finished it.
        if device == "mps":
            torch.mps.synchronize()

    with torch.no_grad():
        before = loss(model, held_out).item()
    for rows in batches[:WARMUP]:
        train(rows)
    times = []
    for start in range(WARMUP, len(batches), STEPS):
        wait()
        tick = perf_counter()
        for rows in batches[start:start + STEPS]:
            error = train(rows)
        wait()
        times.append((perf_counter() - tick) / STEPS)
    with torch.no_grad():
        after = loss(model, held_out).item()
    assert math.isfinite(after) and math.isfinite(error.item())
    label = f"CPU x{threads}" if device == "cpu" else "GPU MPS"
    ms = 1000 * median(times)
    speed = BATCH * (held_out.size(1) - 1) / median(times)
    print(f"{label:9} {ms:7.2f} ms  {speed:9,.0f} chars/s  train {error.item():.4f}"
          f"  validation {before:.5f} -> {after:.5f}"
          f"  ms/step {[round(t * 1000, 2) for t in times]}", flush=True)
    return before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[8, 16, 17, 18, 20, 24, 32, 64, 128, 256],
                        help="Characters per passage, from 1 to 256")
    args = parser.parse_args()
    if any(length < 1 or length > 256 for length in args.lengths):
        parser.error("Lengths must be between 1 and 256.")
    threads = torch.get_num_threads()
    devices = [("cpu", 1)]
    if threads > 1:
        devices.append(("cpu", threads))
    if torch.backends.mps.is_available():
        devices.append(("mps", threads))
    else:
        print("Apple Metal unavailable. Reporting CPU results only.")

    text = tiny_shakespeare()
    ids = {c: i for i, c in enumerate(sorted(set(text)))}
    data = torch.tensor([ids[c] for c in text])
    cut = len(data) * 9 // 10
    print(f"PyTorch {torch.__version__}, float32, seed {args.seed}, batch {BATCH}")
    print(f"Median of {REPEATS} groups of {STEPS} steps after {WARMUP} warmups."
          " Batches are already on the device. Validation uses 32 fixed passages.")
    for length in args.lengths:
        torch.manual_seed(args.seed)
        baseline = Model(len(ids), length)
        count = sum(p.numel() for p in baseline.parameters())
        assert count == 16865 + (length - 8) * WIDTH
        starts = torch.randint(cut - length, (WARMUP + REPEATS * STEPS, BATCH, 1))
        batches = data[starts + torch.arange(length + 1)]
        held_out = data[cut:].unfold(0, length + 1, length)[:BATCH].contiguous()
        print(f"\n{length} characters per passage, {count:,} parameters", flush=True)
        results = []
        for device, n in devices:
            model = Model(len(ids), length)
            model.load_state_dict(baseline.state_dict())
            results.append(measure(model, batches, held_out, device, n))
        for before, after in results:
            assert abs(before - results[0][0]) < 0.001, "Initial losses disagree"
            assert after < before, "Validation loss did not improve"
        losses = [after for _, after in results]
        print(f"Final validation loss spread: {max(losses) - min(losses):.6f}")


if __name__ == "__main__":
    main()
