# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy", "datasets"]
# ///
"""Lesson 3 demo: why bigger models are smarter.

Builds the same tiny Transformer at five sizes, trains each from random weights on
the same Wikipedia text for the same number of steps, and measures the loss on
text none of them saw. To keep it fast, each token is a single character.

Part 1: the scaling curve (more parameters, lower loss).
Part 2: size and data must grow together (a big model on tiny data memorizes).

Run:  uv run scaling_demo.py      (takes about three minutes)
"""
import math
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar

disable_progress_bar()
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CONTEXT, BATCH, STEPS = 96, 48, 1200


# ---------- the data: one character = one token ----------

def load(split, limit):
    text = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"])
    return "".join(ch if 32 <= ord(ch) < 127 or ch == "\n" else "?" for ch in text[:limit])


train_text, test_text = load("train", 3_000_000), load("test", 200_000)
vocabulary = sorted(set(train_text + test_text))
token_id = {ch: i for i, ch in enumerate(vocabulary)}


def encode(text):
    return torch.tensor([token_id[ch] for ch in text], device=DEVICE)


train_ids, test_ids = encode(train_text), encode(test_text)


def batch_from(ids, generator):
    starts = torch.randint(0, len(ids) - CONTEXT - 1, (BATCH,), generator=generator).to(DEVICE)
    index = starts[:, None] + torch.arange(CONTEXT + 1, device=DEVICE)
    chunk = ids[index]
    return chunk[:, :-1], chunk[:, 1:]  # the input, and the next token at every position


# ---------- the model: a small Transformer ----------

class Layer(torch.nn.Module):
    """One layer: attention (tokens look back), then a feed-forward network (each token alone)."""

    def __init__(self, hidden_size, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = torch.nn.LayerNorm(hidden_size), torch.nn.LayerNorm(hidden_size)
        self.query_key_value = torch.nn.Linear(hidden_size, 3 * hidden_size)
        self.attention_out = torch.nn.Linear(hidden_size, hidden_size)
        self.feed_forward = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 4 * hidden_size), torch.nn.GELU(),
            torch.nn.Linear(4 * hidden_size, hidden_size))

    def forward(self, hidden):
        batch, length, size = hidden.shape
        q, k, v = self.query_key_value(self.norm1(hidden)).split(size, dim=2)
        shape = (batch, length, self.heads, size // self.heads)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        looked_back = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # backward only
        looked_back = looked_back.transpose(1, 2).reshape(batch, length, size)
        hidden = hidden + self.attention_out(looked_back)          # add to the residual stream
        return hidden + self.feed_forward(self.norm2(hidden))      # add again


class TinyTransformer(torch.nn.Module):
    def __init__(self, layers, hidden_size, heads):
        super().__init__()
        self.embedding = torch.nn.Embedding(len(vocabulary), hidden_size)
        self.position = torch.nn.Embedding(CONTEXT, hidden_size)
        self.layers = torch.nn.ModuleList(Layer(hidden_size, heads) for _ in range(layers))
        self.final_norm = torch.nn.LayerNorm(hidden_size)
        self.unembedding = torch.nn.Linear(hidden_size, len(vocabulary))

    def forward(self, ids):
        hidden = self.embedding(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))
        for layer in self.layers:
            hidden = layer(hidden)
        return self.unembedding(self.final_norm(hidden))  # logits: a score for every token


def loss_on(model, ids, generator, batches=20):
    model.eval()
    with torch.no_grad():
        total = 0.0
        for _ in range(batches):
            x, y = batch_from(ids, generator)
            total += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    model.train()
    return total / batches


def train(layers, hidden_size, heads, ids=train_ids, steps=STEPS):
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    model = TinyTransformer(layers, hidden_size, heads).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3 if hidden_size <= 64 else 1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, optimizer.param_groups[0]["lr"], total_steps=steps)
    started = time.time()
    for _ in range(steps):
        x, y = batch_from(ids, generator)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
    check = torch.Generator().manual_seed(1)
    return model, loss_on(model, ids, check), loss_on(model, test_ids, check), time.time() - started


def write(model, start="The ", length=110):
    torch.manual_seed(0)
    ids = encode(start)[None]
    for _ in range(length):
        probs = torch.softmax(model(ids[:, -CONTEXT:])[0, -1] / 0.7, dim=-1)
        ids = torch.cat([ids, torch.multinomial(probs, 1)[None]], dim=1)
    return "".join(vocabulary[i] for i in ids[0].tolist()).replace("\n", " ")


def title(text):
    print("\n" + "=" * 76 + f"\n{text}\n" + "=" * 76)


# ---------- part 1 ----------

SIZES = [(1, 16, 2), (2, 32, 2), (3, 64, 4), (4, 128, 4), (6, 256, 8)]
print(f"Running on {DEVICE}. {len(vocabulary)} tokens (characters). "
      f"Blind guessing would score a loss of {math.log(len(vocabulary)):.2f}.")

title(f"PART 1: THE SAME MODEL AT FIVE SIZES ({STEPS} training steps each, same text)")
print(f"\n  {'layers':>6} {'hidden size':>12} {'parameters':>12} {'loss on unseen text':>21}   (lower is better)")
results = []
for layers, hidden_size, heads in SIZES:
    model, practice_loss, unseen_loss, seconds = train(layers, hidden_size, heads)
    count = sum(p.numel() for p in model.parameters())
    results.append((layers, hidden_size, count, practice_loss, unseen_loss, model))
    print(f"  {layers:>6} {hidden_size:>12} {count:>12,} {unseen_loss:>10.3f}  {'#' * round(unseen_loss * 16)}"
          f"  [{seconds:.0f} s]")

print("\n  The rule from the lesson: parameters are roughly layers x hidden size x hidden size x 12.")
for layers, hidden_size, count, *_ in results[-2:]:
    print(f"    {layers} x {hidden_size} x {hidden_size} x 12 = {layers * hidden_size ** 2 * 12:,}"
          f"   (actual: {count:,})")

print('\n  What each one writes after "The " (same random seed):')
for layers, hidden_size, count, _, _, model in results:
    print(f"\n    {count:>9,} parameters: {write(model)}")

# ---------- part 2 ----------

title("PART 2: SIZE AND DATA MUST GROW TOGETHER")
tiny_ids = train_ids[:3000]
print(f"\n  Tiny data = the first {len(tiny_ids):,} characters only.  Full data = {len(train_ids):,} characters.")
print(f"\n  {'model':<26}{'data':<8}{'loss on practice text':>23}{'loss on unseen text':>22}")
small, big = results[1], results[3]
for name, (layers, hidden_size, count, practice_loss, unseen_loss, _) in [("small", small), ("big", big)]:
    heads = 2 if hidden_size <= 32 else 4
    _, tiny_practice, tiny_unseen, _ = train(layers, hidden_size, heads, ids=tiny_ids)
    label = f"{name} ({count:,})"
    print(f"  {label:<26}{'tiny':<8}{tiny_practice:>23.3f}{tiny_unseen:>22.3f}")
    print(f"  {label:<26}{'full':<8}{practice_loss:>23.3f}{unseen_loss:>22.3f}")
print("\n  A low loss on practice text with a high loss on unseen text means the model")
print("  memorized its practice text instead of learning patterns (overfitting).")
