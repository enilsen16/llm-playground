# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""Needle demo: watch MoBA find facts hidden far back in a long text.

The puzzle:
    noise noise v9 k3 noise noise noise ... v2 k7 noise ... v5 k1 noise ...  ? k7  ? k3 ...
A few facts ("k7 is v2", written as the value then the key) hide in a long run of random
noise. At the end the model is asked each key and must answer its value.

Layer 1 is the same in every model: each token reads only its own block of 16 tokens,
which is enough to tie each key to the value just before it. Layer 2 is where they differ:
  dense    reads every earlier token.
  window   reads only the last 48 tokens: the same budget as MoBA, but always the most
           recent text. The facts are out of its reach, so it can only guess.
  moba     reads its own block plus the 2 earlier blocks whose summary (the average of
           the block's keys) best matches what it is looking for.

What it shows (one run on an Apple GPU; exact numbers move a little between runs):
  1. Dense learns the puzzle (~98%). The window can only guess (~8%).
  2. MoBA trained from scratch gets stuck (~17%). Its block choice has no gradient: it
     can learn to match keys only in blocks it already reads, and it reads the right
     block only once it matches keys. This puzzle is the worst case: one exact key in
     pure noise. (The MoBA paper did train from scratch on real text, where nearby
     blocks share words and topics.) So next we start from the trained dense model, as
     DeepSeek's sparse attention and MoBA's 1M-token model did.
  3. Take the trained dense model and switch layer 2 to MoBA, with no extra training.
     It now reads 48 of 1024 tokens and still gets ~40% right, against ~10% when its
     picks are replaced with random blocks. The picture shows which blocks it read.
  4. Its weak spot: a block's average key blurs the one key the question needs. With the
     same 48-token budget, smaller blocks give sharper averages: blocks of 4 find the
     fact ~97% of the time, blocks of 16 only ~40%.

Training starts on short texts (128 tokens) and then moves to long ones (1024 tokens).
Learning to match keys straight away in a long, noisy text is very slow; learning it on
short texts first is quick, and the skill carries over. Real long-context models are
trained the same way.

Run:  uv run needle_demo.py      (takes about two minutes on an Apple GPU)
"""
import copy
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(int(os.environ.get("SEED", 0)))
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def env(name, default):
    return type(default)(os.environ.get(name, default))


SHORT_T, LONG_T = env("SHORT_T", 128), env("LONG_T", 1024)
SHORT_STEPS, LONG_STEPS = env("SHORT_STEPS", 5000), env("LONG_STEPS", 300)
BLOCK = 16                            # layer 1 reads only its own block of 16
MOBA_BLOCK, TOPK = 16, 3              # MoBA reads its own block + 2 picked blocks
WINDOW = MOBA_BLOCK * TOPK            # the window model reads the same 48 tokens
PAIRS = env("PAIRS", 4)
N_NOISE, N_KEYS, N_VALUES = 64, 16, 16
DIM, HEADS = 128, 2
BATCH, LR = 32, 1e-3

NOISE0, KEY0, VAL0 = 0, N_NOISE, N_NOISE + N_KEYS
ASK = VAL0 + N_VALUES                 # the "?" before each question
VOCAB = ASK + 1


def title(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


# --- the puzzle ---------------------------------------------------------------

def make_puzzles(n, T, gen=None):
    """tokens (n, T); targets (n, T), -1 where nothing is asked; fact position per question."""
    tokens = torch.randint(NOISE0, NOISE0 + N_NOISE, (n, T), generator=gen)
    targets = torch.full((n, T), -1)
    q_start = T - 2 * PAIRS                         # ? kA ? kB ...
    fact_blocks = q_start // BLOCK                  # facts go in blocks before the questions
    # Each fact sits inside its own block, so one block summary holds the whole fact.
    blocks = torch.stack([torch.randperm(fact_blocks, generator=gen)[:PAIRS] for _ in range(n)])
    pos = blocks * BLOCK + torch.randint(0, BLOCK - 1, (n, PAIRS), generator=gen)
    keys = torch.stack([torch.randperm(N_KEYS, generator=gen)[:PAIRS] for _ in range(n)]) + KEY0
    vals = torch.randint(VAL0, VAL0 + N_VALUES, (n, PAIRS), generator=gen)
    rows = torch.arange(n)[:, None]
    tokens[rows, pos] = vals
    tokens[rows, pos + 1] = keys
    order = torch.stack([torch.randperm(PAIRS, generator=gen) for _ in range(n)])
    qk = q_start + 1 + 2 * torch.arange(PAIRS)
    tokens[:, qk - 1] = ASK
    tokens[:, qk] = keys.gather(1, order)
    targets[:, qk] = vals.gather(1, order)
    return tokens, targets, (pos + 1).gather(1, order)


def question_positions(T):
    return T - 2 * PAIRS + 1 + 2 * torch.arange(PAIRS)


# --- the model ----------------------------------------------------------------

def rope(x):
    d = x.shape[-1] // 2
    freqs = 1.0 / (10000 ** (torch.arange(d, device=x.device) / d))
    ang = torch.arange(x.shape[-2], device=x.device)[:, None] * freqs
    cos, sin = ang.cos(), ang.sin()
    return torch.cat([x[..., :d] * cos - x[..., d:] * sin, x[..., :d] * sin + x[..., d:] * cos], -1)


def moba_picks(q, k, mode="learned"):
    """Which blocks each token reads: (B, H, T, blocks) bool. Always includes its own block."""
    B, H, T, D = k.shape
    nb = T // MOBA_BLOCK
    own = torch.arange(T, device=q.device) // MOBA_BLOCK
    if mode == "learned":
        summary = k.view(B, H, nb, MOBA_BLOCK, D).mean(3)          # one averaged key per block
        score = q @ summary.transpose(-1, -2)                 # how well each block matches
    else:  # "random": the same number of earlier blocks, chosen at random
        score = torch.rand(B, H, T, nb, device=q.device)
    score = score.masked_fill(torch.arange(nb, device=q.device) > own[:, None], -math.inf)
    score[:, :, torch.arange(T, device=q.device), own] = math.inf
    top = score.topk(min(TOPK, nb), dim=-1)
    picks = torch.zeros_like(score, dtype=torch.bool)
    picks.scatter_(-1, top.indices, top.values > -math.inf)
    return picks


class Attention(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.out = nn.Linear(DIM, DIM, bias=False)
        self.pick_mode = "learned"
        self.last_picks = None

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
        i = torch.arange(T, device=x.device)
        causal = i[None, :] <= i[:, None]
        if self.kind == "local":
            # Layer 1 needs word order to tie each key to the value before it.
            q, k = rope(q), rope(k)
            mask = causal & (i[:, None] // BLOCK == i[None, :] // BLOCK)
        elif self.kind == "dense":
            mask = causal
        elif self.kind == "window":
            mask = causal & (i[:, None] - i[None, :] < WINDOW)
        else:
            picks = moba_picks(q, k, self.pick_mode)
            self.last_picks = picks
            mask = picks.repeat_interleave(MOBA_BLOCK, dim=-1) & causal
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T, DIM))


class Layer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.attn = Attention(kind)
        self.mlp = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class TinyModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, DIM)
        # Layer 1 reads only its own block. Layer 2 looks facts up by content only (no
        # word order), and is the only difference between the three models.
        self.layers = nn.ModuleList([Layer("local"), Layer(kind)])
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, VOCAB, bias=False)

    def forward(self, tokens):
        x = self.emb(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.head(self.norm(x))

    def set_pick_mode(self, mode):
        self.layers[1].attn.pick_mode = mode


# --- train and test -----------------------------------------------------------

TEST = make_puzzles(512, LONG_T, torch.Generator().manual_seed(123))


def accuracy(model, mode="learned"):
    model.set_pick_mode(mode)
    tokens, targets, _ = TEST
    hits = []
    with torch.no_grad():
        for s in range(0, len(tokens), 64):
            tok, tgt = tokens[s:s + 64].to(DEVICE), targets[s:s + 64].to(DEVICE)
            hits.append((model(tok).argmax(-1) == tgt)[tgt >= 0].float())
    model.set_pick_mode("learned")
    return torch.cat(hits).mean().item()


def train(kind):
    model = TinyModel(kind).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    start = time.time()
    for step in range(1, SHORT_STEPS + LONG_STEPS + 1):
        T = SHORT_T if step <= SHORT_STEPS else LONG_T
        tok, tgt, _ = make_puzzles(BATCH, T)
        tok, tgt = tok.to(DEVICE), tgt.to(DEVICE)
        loss = F.cross_entropy(model(tok).view(-1, VOCAB), tgt.view(-1), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"  {kind:6s} step {step:5d} ({T:4d}-token texts)  loss {loss.item():.3f}  "
                  f"right on long texts {accuracy(model):5.1%}  ({time.time() - start:.0f}s)",
                  flush=True)
    return model


# --- look inside MoBA ---------------------------------------------------------

def found_rate(model):
    """How often layer 2's picks, at a question, include the block that holds its fact."""
    tokens, _, fact_pos = TEST
    qpos = question_positions(LONG_T)
    hits = []
    with torch.no_grad():
        for s in range(0, len(tokens), 64):
            model(tokens[s:s + 64].to(DEVICE))
            picks = model.layers[1].attn.last_picks[:, :, qpos].any(1).cpu()  # any head
            want = fact_pos[s:s + 64] // MOBA_BLOCK
            hits.append(picks.gather(-1, want[..., None]).squeeze(-1).float())
    return torch.cat(hits).mean().item()


def name(tok):
    tok = int(tok)
    if tok >= ASK:
        return "?"
    if tok >= VAL0:
        return f"v{tok - VAL0}"
    if tok >= KEY0:
        return f"k{tok - KEY0}"
    return "."


def show_questions(model, puzzle=0):
    tokens, targets, fact_pos = TEST
    tok = tokens[puzzle:puzzle + 1]
    with torch.no_grad():
        guess = model(tok.to(DEVICE)).argmax(-1)[0].cpu()
    picks = model.layers[1].attn.last_picks[0].any(0).cpu()   # (T, blocks), any head
    qpos = question_positions(LONG_T)
    nb = LONG_T // MOBA_BLOCK
    print(f"One {LONG_T}-token text = {nb} blocks of {MOBA_BLOCK}. Each row is one question.")
    print("  F = block with the fact, read     f = block with the fact, NOT read")
    print("  # = other block MoBA read         . = block skipped")
    print("  ? = the question's own block (always read)")
    for j, p in enumerate(qpos):
        want = int(fact_pos[puzzle, j]) // MOBA_BLOCK
        row = ""
        for b in range(nb):
            if b == want:
                row += "F" if picks[p, b] else "f"
            elif b == int(p) // MOBA_BLOCK:
                row += "?"
            else:
                row += "#" if picks[p, b] else "."
        ok = "right" if guess[p] == targets[puzzle, p] else "wrong"
        key, answer = name(tok[0, p]), name(guess[p])
        print(f"  ? {key:3s} -> {answer:3s} {ok:5s}  {row}")


def as_moba(dense_model):
    """The trained dense model, with layer 2 switched to MoBA. No extra training."""
    model = copy.deepcopy(dense_model)
    model.layers[1].attn.kind = "moba"
    return model


if __name__ == "__main__":
    title(f"Facts hidden in {LONG_T}-token texts; window and MoBA each read {WINDOW} tokens")
    print(f"{PAIRS} facts per text. Guessing scores {1 / N_VALUES:.1%}.")
    models = {kind: train(kind) for kind in ["dense", "window", "moba"]}
    switched = as_moba(models["dense"])

    title("How often each model answers right, on long texts it has never seen")
    print(f"  dense                          {accuracy(models['dense']):6.1%}")
    print(f"  window (last {WINDOW} tokens only)    {accuracy(models['window']):6.1%}")
    print(f"  MoBA, trained from scratch     {accuracy(models['moba']):6.1%}")
    print(f"  dense, switched to MoBA        {accuracy(switched):6.1%}")
    print(f"  ...with random picks instead   {accuracy(switched, 'random'):6.1%}")

    title("Which blocks the switched MoBA model read when answering")
    show_questions(switched)
    nb = LONG_T // MOBA_BLOCK
    print(f"\nOver all test questions, it read the fact's block {found_rate(switched):.0%} of the "
          f"time.\nRandom picks (2 heads x 2 blocks of ~{nb}) would find it about {4 / nb:.0%}.")

    title(f"Smaller blocks, same budget: about {WINDOW} tokens read per question")
    print("  block size x blocks read   right   read the fact's block")
    for MOBA_BLOCK, TOPK in [(4, 12), (8, 6), (16, 3), (32, 2)]:
        print(f"  {MOBA_BLOCK:6d}     x {TOPK:2d} = {MOBA_BLOCK * TOPK:3d}   "
              f"{accuracy(switched):6.1%}   {found_rate(switched):6.0%}")
