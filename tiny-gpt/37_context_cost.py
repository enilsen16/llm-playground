# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy", "tokenizers==0.23.3"]
# ///
"""Count attention scores in Part 36's GPT. Run with uv run tiny-gpt/37_context_cost.py."""
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

WINDOW, WIDTH, HEADS, GROUPS, DEPTH = 64, 128, 4, 2, 3
SIZE = WIDTH // HEADS


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, GROUPS * SIZE, bias=False)
        self.value = nn.Linear(WIDTH, GROUPS * SIZE, bias=False)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.register_buffer("allowed", torch.ones(WINDOW, WINDOW, dtype=torch.bool).tril())
        speed = 10000.0 ** (-torch.arange(0, SIZE, 2).float() / SIZE)
        angles = torch.outer(torch.arange(WINDOW).float(), speed)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, cache):
        # One passage at a time. Each head gets a row for each new token.
        start = cache[0].size(1) if cache else 0
        end = start + len(x)
        if end > WINDOW:
            raise ValueError("This GPT has a 64-token window.")

        def split(layer):
            return layer(x).view(len(x), -1, SIZE).transpose(0, 1)

        def rotate(z):
            a, b = z[..., ::2], z[..., 1::2]
            c, s = self.cos[start:end], self.sin[start:end]
            return torch.stack((a*c - b*s, a*s + b*c), dim=-1).flatten(-2)

        q, k, v = rotate(split(self.query)), rotate(split(self.key)), split(self.value)
        if cache:
            k = torch.cat((cache[0], k), dim=1)
            v = torch.cat((cache[1], v), dim=1)
        cache[:] = [k, v]
        k = k.repeat_interleave(HEADS // GROUPS, dim=0)
        v = v.repeat_interleave(HEADS // GROUPS, dim=0)

        scores = (q @ k.transpose(-2, -1)) / SIZE**0.5
        mask = self.allowed[start:end, :end]
        self.grid = scores[0].shape
        self.visible = mask.sum().item()
        shares = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        return self.mix((shares @ v).transpose(0, 1).reshape(len(x), WIDTH))


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        hidden = round(8 * WIDTH / 3)
        self.value = nn.Linear(WIDTH, hidden)
        self.gate = nn.Linear(WIDTH, hidden)
        self.down = nn.Linear(hidden, WIDTH)

    def forward(self, x):
        return self.down(self.value(x) * F.silu(self.gate(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.before_attention = nn.RMSNorm(WIDTH, eps=1e-5)
        self.attention = Attention()
        self.before_ff = nn.RMSNorm(WIDTH, eps=1e-5)
        self.ff = SwiGLU()

    def forward(self, x, cache):
        x = x + self.attention(self.before_attention(x), cache)
        return x + self.ff(self.before_ff(x))


class GPT(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.token = nn.Embedding(vocabulary, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.before_readout = nn.RMSNorm(WIDTH, eps=1e-5)
        self.readout = nn.Linear(WIDTH, vocabulary)

    def forward(self, ids, cache):
        x = self.token(ids)
        for block, past in zip(self.blocks, cache, strict=True):
            x = block(x, past)
        return self.readout(self.before_readout(x))

    def counts(self):
        traces = {(b.attention.grid.numel(), b.attention.visible) for b in self.blocks}
        assert len(traces) == 1
        return traces.pop()


def load(kind, device):
    path = Path(__file__).with_name(f"tokens-{kind}-1337-2000.pt")
    if path.exists():
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = GPT(len(data["vocab"]))
        model.load_state_dict(data["weights"])
        tok = Tokenizer.from_str(data["tokenizer"]) if data["tokenizer"] else None
        print(f"Loaded {path.name}")
        return model.eval().to(device), data["vocab"], tok
    print(f"{kind}: using random weights and example token IDs. Grid sizes are unchanged.")
    return GPT(65 if kind == "char" else 256).eval().to(device), None, None


def trace(model, ids):
    n = len(ids)
    cache = [[] for _ in model.blocks]
    full = model(ids, cache)
    square, visible = model.counts()
    assert (square, visible) == (n*n, n*(n+1)//2)
    size = sum(t.numel() * t.element_size() for pair in cache for t in pair)
    assert size == n * DEPTH * GROUPS * SIZE * 2 * 4

    # Replay the same passage, reusing the prefix for the final token.
    past = [[] for _ in model.blocks]
    if n > 1:
        model(ids[:-1], past)
    last = model(ids[-1:], past)
    assert model.counts() == (n, n)
    torch.testing.assert_close(last[0], full[-1], atol=1e-4, rtol=1e-4)
    print(f"{n:6} {square:10,} {visible:10,} {n:13} {size / 1024:11g}")


@torch.inference_mode()
def main():
    torch.manual_seed(1337)
    torch.set_num_threads(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device {device}. Scores per head in one block. KV storage across all blocks.")
    text = ("rainbows and the trainers " * 3)[:WINDOW]
    for kind in ("char", "bpe"):
        model, vocab, tok = load(kind, device)
        print("Tokens  Full grid    Allowed   Last cached      KV KiB")
        if kind == "char":
            ids = [vocab.index(c) for c in text] if vocab else list(range(WINDOW))
            for n in (1, 4, 8, 16, 32, 64):
                trace(model, torch.tensor(ids[:n], device=device))
        phrase = "the trainers"
        pieces = list(phrase) if kind == "char" else ["the", " ", "t", "ra", "in", "er", "s"]
        if tok:
            assert tok.encode(phrase).tokens == pieces
        print("Same words:", " | ".join("␣" if p == " " else p for p in pieces))
        ids = [vocab.index(p) for p in pieces] if vocab else list(range(len(pieces)))
        trace(model, torch.tensor(ids, device=device))
    print("All cached final scores agree with full passes within tolerance.")


if __name__ == "__main__":
    main()
