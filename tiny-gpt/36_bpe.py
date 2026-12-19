# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy", "tokenizers==0.23.3"]
# ///
"""Part 36. Same passage, different tokens. Compare characters and learned BPE."""

import argparse
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter
from urllib.request import urlopen

import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers
from torch import nn
from torch.nn import functional as F

SOURCE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)
CONFIG = (64, 128, 3, 0.0, 2)
PROMPTS = ("\n", "trainers", "brothers")
SPAN, BATCH = 64, 32


def tiny_shakespeare():
    path = Path(__file__).with_name("input.txt")
    if not path.exists():
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def fit(train):
    # Tiny Shakespeare is ASCII, so each character here is also one byte.
    assert train.isascii() and len(set(train)) == 65
    tok = Tokenizer(models.BPE())
    # Merge letters inside words only. Each space and newline stays visible.
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("[^A-Za-z]"), behavior="isolated")
    tok.train_from_iterator(train.splitlines(keepends=True),
                            trainer=trainers.BpeTrainer(vocab_size=256, show_progress=False))
    return tok


def encode(text, vocab, tok):
    if tok is None:
        lookup = {c: i for i, c in enumerate(vocab)}
        ids = [lookup[c] for c in text if c in lookup]
    else:
        ids = tok.encode(text).ids
    if "".join(vocab[i] for i in ids) != text:
        raise ValueError("Use only characters in the training alphabet")
    return ids


def prepare(text):
    cut = len(text) * 9 // 10
    train, held = text[:cut], text[cut:]
    tok = fit(train)
    alphabet = sorted(set(train))
    vocab = [tok.id_to_token(i) for i in range(tok.get_vocab_size())]
    assert vocab[:65] == alphabet and len(vocab) == 256
    print("First merges:", json.loads(tok.to_str())["model"]["merges"][:8])
    corpora = {}
    for name, pieces, tokenizer in (("char", alphabet, None), ("bpe", vocab, tok)):
        train_ids = encode(train, pieces, tokenizer)
        test_ids = encode(held, pieces, tokenizer)
        print(f"{name}: vocab {len(pieces)}, train {len(train_ids):,} tokens,"
              f" validation {len(test_ids):,} tokens for {len(held):,} characters")
        print("First 64:", [pieces[i] for i in test_ids[:SPAN]])
        print("Short prompt:", [pieces[i] for i in encode("the trainers", pieces, tokenizer)])
        windows = len(test_ids) // SPAN
        covered = sum(len(pieces[i]) for i in test_ids[:windows * SPAN])
        print(f"Mean characters per full window: {covered / windows:.2f}")
        # Both models start with the same preceding character. Score the entire
        # held-out passage, including the short final window.
        seq = torch.tensor([pieces.index(train[-1])] + test_ids)
        pad = -len(test_ids) % SPAN
        rows = F.pad(seq, (0, pad)).unfold(0, SPAN + 1, SPAN)
        corpora[name] = (pieces, tokenizer, torch.tensor(train_ids), rows, len(test_ids), len(held))
    return corpora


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
        summary = (self.drop_shares(shares) @ v).transpose(1, 2)
        return self.drop_output(self.mix(summary.reshape(b, t, width)))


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
    def __init__(self, vocab, length, width, depth, rate, groups):
        super().__init__()
        # Make the shared character rows and the Transformer blocks start alike.
        self.token = nn.Embedding(65, width)
        self.readout = nn.Linear(width, 65)
        # Preserve the Part 26 initialization.
        with torch.random.fork_rng(devices=[]):
            # Match the random draws in Part 30 without keeping a position table.
            _ = nn.Embedding(length, width)
            self.blocks = nn.Sequential(*(Block(length, width, rate) for _ in range(depth)))
            for block in self.blocks:
                block.widen(width)
            for block in self.blocks:
                block.ff = SwiGLU(block.ff)
            for block in self.blocks:
                block.attention.group_kv(groups)
        if vocab > 65:
            token = nn.Embedding(vocab, width)
            readout = nn.Linear(width, vocab)
            with torch.no_grad():
                token.weight[:65].copy_(self.token.weight)
                readout.weight[:65].copy_(self.readout.weight)
                readout.bias[:65].copy_(self.readout.bias)
            self.token, self.readout = token, readout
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
def grade(model, rows, targets, chars):
    # A per-token loss uses different units for the two models. Sum the cost
    # of the canonical token sequence in bits and divide by original characters.
    model.eval()
    penalties = []
    for part in rows.split(128):
        logits = model(part[:, :-1])
        penalties.append(F.cross_entropy(logits.flatten(0, 1), part[:, 1:].flatten(),
                                         reduction="none"))
    model.train()
    return torch.cat(penalties)[:targets].sum().item() / (math.log(2) * chars)


@torch.no_grad()
def sample(model, vocab, tok, seed, prompts, size=240):
    model.cpu().eval()
    samples, probabilities = {}, {}
    for prompt in prompts:
        ids = torch.tensor([encode(prompt, vocab, tok)])
        if not ids.size(1):
            raise ValueError("Give at least one character")
        gen = torch.Generator().manual_seed(seed)
        parts = []
        start = perf_counter()
        chars = 0
        while chars < size:
            probs = model(ids[:, -SPAN:])[:, -1].softmax(-1)
            if not parts:
                probabilities[prompt] = probs[0].tolist()
            pick = torch.multinomial(probs, 1, generator=gen)
            ids = torch.cat((ids, pick), dim=1)
            piece = vocab[pick.item()]
            parts.append(piece)
            chars += len(piece)
        seconds = perf_counter() - start
        samples[prompt] = "".join(parts)[:size]
        space = probabilities[prompt][vocab.index(" ")]
        print(f"{prompt!r}: next space {space:.2%}, {len(parts)} picks,"
              f" {size / seconds:,.0f} chars/s, {samples[prompt]!r}")
    return samples, probabilities


def train(name, args, corpus, device):
    vocab, tok, data, held, targets, chars = corpus
    torch.manual_seed(args.seed)
    model = Model(len(vocab), *CONFIG).to(device)
    count = sum(p.numel() for p in model.parameters())
    assert count == 560703 + (len(vocab) - 65) * 257
    print(f"{name}: {count:,} parameters, {SPAN} tokens per context", flush=True)
    gen = torch.Generator().manual_seed(args.seed)
    starts = torch.randint(len(data) - SPAN, (args.steps, BATCH, 1), generator=gen)
    batches = data[starts + torch.arange(SPAN + 1)]
    widths = torch.tensor([len(piece) for piece in vocab])
    seen = widths[batches[:, :, 1:]].sum((1, 2)).cumsum(0)
    # Also check BPE near the character model's total training text budget.
    match = int((seen - args.steps * BATCH * SPAN).abs().argmin()) + 1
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
        if step in (1, match, args.steps) or step % 500 == 0:
            sync()
            seconds += perf_counter() - start
            val = grade(model, held, targets, chars)
            assert math.isfinite(val)
            speed = step * SPAN * BATCH / seconds
            mb = torch.mps.current_allocated_memory() / 2**20 if device == "mps" else 0
            print(f"{step:5} batch {error.item():.4f} validation {val:.4f} bits/char, {seen[step-1]:,} chars"
                  f"  {seconds:.2f}s  {speed:,.0f} targets/s  live MPS {mb:.1f} MiB", flush=True)
            history.append((step, val, seconds, int(seen[step-1])))
            sync()
            start = perf_counter()
    samples, probabilities = sample(model, vocab, tok, args.seed, PROMPTS)
    path = Path(__file__).with_name(f"tokens-{name}-{args.seed}-{args.steps}.pt")
    torch.save(dict(vocab=vocab, tokenizer=tok.to_str() if tok else None,
                    weights=model.state_dict(), history=history, seed=args.seed,
                    samples=samples, probabilities=probabilities), path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Only fit and compare tokenizers")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--runs", nargs="+", choices=("char", "bpe"), default=["char", "bpe"])
    parser.add_argument("--load", type=Path)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.load:
        saved = torch.load(args.load, map_location="cpu", weights_only=True)
        tok = Tokenizer.from_str(saved["tokenizer"]) if saved["tokenizer"] else None
        vocab = saved["vocab"]
        model = Model(len(vocab), *CONFIG)
        model.load_state_dict(saved["weights"])
        prompts = [args.prompt] if args.prompt is not None else PROMPTS
        samples, _ = sample(model, vocab, tok, saved["seed"], prompts)
        if args.prompt is None:
            print("Exact sample replay:", samples == saved["samples"])
        return
    if args.steps < 1 or args.prompt is not None:
        parser.error("Use positive steps. A custom prompt requires --load.")
    corpora = prepare(tiny_shakespeare())
    if args.example:
        return
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training on {device}, {platform.machine()}, PyTorch {torch.__version__},"
          f" seed {args.seed}, {args.steps * SPAN * BATCH:,} targets per run, temperature 1")
    for name in args.runs:
        train(name, args, corpora[name], device)
    if sys.platform in ("darwin", "linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"Process peak: {peak / (2**20 if sys.platform == 'darwin' else 1024):.1f} MiB")


if __name__ == "__main__":
    main()
