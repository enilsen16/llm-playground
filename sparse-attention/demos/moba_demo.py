# /// script
# requires-python = ">=3.10"
# dependencies = ["torch"]
# ///
"""MoBA demo: watch sparse attention pick which blocks of text to read.

The puzzle (a tiny version of the "associative recall" test from the Zoology paper):
    k17 v20  k5 v8  k40 v12  ... (40 pairs) ...   k5 ?  k40 ?  k17 ?  ...
The model must answer each "kNN ?" with the value that came right after kNN earlier.

The text is cut into blocks of 8 tokens. A normal ("dense") model may look at every
earlier token. A MoBA model looks at only 2 blocks per token: its own block plus the
1 earlier block whose summary (the average of that block's keys) best matches what
it is looking for. Reading other blocks is the only way to answer (own block only
scores at chance), but at this tiny size the block summary is often too blurry to find
the pair, and the model works around it by spreading pairs into other tokens' notebooks.

The dense model learns the puzzle with a sudden "click" that can come anywhere from
about 10,000 steps to never within this run. If it stays near 8%, that is a run that
did not click yet, not a broken model.

We train both from scratch on the same puzzles, then:
  1. compare how often each answers right,
  2. show which blocks MoBA picked for one question, and where the answer was,
  3. replace MoBA's picks with random blocks, to show the picking is what makes it work.

Run:  uv run moba_demo.py      (takes about three minutes on an Apple GPU)
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

N_KEYS, N_VALUES = 64, 64            # token ids: keys 0-63, values 64-127
PAIRS, QUESTIONS = 40, 16            # 40 pairs (80 tokens) + 16 questions = 96 tokens
T = 2 * PAIRS + QUESTIONS
BLOCK, TOPK = 8, 2                   # 12 blocks of 8 tokens; read own block + 1 picked
DIM, HEADS, LAYERS = 128, 4, 2
STEPS, BATCH, LR = 20000, 64, 1e-3   # the trick "clicks" suddenly, often after ~10,000 steps


def title(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


# --- the puzzle ---------------------------------------------------------------

def make_puzzles(n):
    """Returns tokens (n, T), targets (n, T) with -1 where nothing is asked, and answer positions."""
    keys = torch.stack([torch.randperm(N_KEYS)[:PAIRS] for _ in range(n)])
    vals = torch.randint(N_KEYS, N_KEYS + N_VALUES, (n, PAIRS))
    asked = torch.stack([torch.randperm(PAIRS)[:QUESTIONS] for _ in range(n)])  # which pairs
    tokens = torch.empty(n, T, dtype=torch.long)
    tokens[:, 0:2 * PAIRS:2] = keys
    tokens[:, 1:2 * PAIRS:2] = vals
    tokens[:, 2 * PAIRS:] = keys.gather(1, asked)
    targets = torch.full((n, T), -1, dtype=torch.long)
    targets[:, 2 * PAIRS:] = vals.gather(1, asked)
    answer_pos = 2 * asked + 1                                   # where each answer sits
    return tokens, targets, answer_pos


# --- a tiny transformer with optional MoBA -------------------------------------

def rope(x):
    d = x.size(-1)
    freq = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = torch.arange(x.size(-2), device=x.device).float()[:, None] * freq
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * ang.cos() - x2 * ang.sin(), x1 * ang.sin() + x2 * ang.cos()], dim=-1)


def moba_picks(q, k, mode):
    """For every token: which blocks it may read. Bool (B, H, T, n_blocks)."""
    B, H, T_, D = q.shape
    nb = T_ // BLOCK
    summary = k.view(B, H, nb, BLOCK, D).mean(3)                 # one summary per block
    score = q @ summary.transpose(-2, -1)                        # (B, H, T, nb)
    if mode == "random":
        score = torch.rand_like(score)
    if mode == "own":                                            # read nothing but its own block
        score = torch.full_like(score, -math.inf)
    own = (torch.arange(T_, device=q.device) // BLOCK)[:, None]
    blk = torch.arange(nb, device=q.device)[None, :]
    score = score.masked_fill(blk > own, -math.inf).masked_fill(blk == own, math.inf)
    top_val, top_idx = score.topk(TOPK, dim=-1)
    picks = torch.zeros_like(score, dtype=torch.bool)
    picks.scatter_(-1, top_idx, top_val > -math.inf)
    return picks


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.out = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x, moba, mode="learned"):
        B, T_, _ = x.shape
        q, k, v = self.qkv(x).view(B, T_, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        causal = torch.ones(T_, T_, dtype=torch.bool, device=x.device).tril()
        self.picks = None
        if moba:
            with torch.no_grad():
                self.picks = moba_picks(q, k, mode)
            mask = self.picks.repeat_interleave(BLOCK, dim=-1) & causal
        else:
            mask = causal
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T_, DIM))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.attn = Attention()
        self.ff = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x, moba, mode):
        x = x + self.attn(self.n1(x), moba, mode)
        return x + self.ff(self.n2(x))


class TinyModel(nn.Module):
    def __init__(self, moba):
        super().__init__()
        self.moba = moba
        self.embed = nn.Embedding(N_KEYS + N_VALUES, DIM)
        self.layers = nn.ModuleList([Layer() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, N_KEYS + N_VALUES, bias=False)

    def forward(self, tokens, mode="learned"):
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x, self.moba, mode)
        return self.head(self.norm(x))


# --- training and scoring ----------------------------------------------------

def train(model, name):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    start = time.time()
    for step in range(1, STEPS + 1):
        lr = LR * min(1.0, step / 100) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
        for g in opt.param_groups:
            g["lr"] = lr
        tokens, targets, _ = make_puzzles(BATCH)
        tokens, targets = tokens.to(DEVICE), targets.to(DEVICE)
        loss = F.cross_entropy(model(tokens).flatten(0, 1), targets.flatten(), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 2500 == 0:
            print(f"    {name:>5} step {step:>4}: how wrong = {loss.item():.3f}, "
                  f"right answers = {score(model):5.1%}   ({time.time() - start:.0f}s)")


def test_puzzles(n=512, seed=123):
    """The same new puzzles every time, without disturbing the training randomness."""
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    out = make_puzzles(n)
    torch.set_rng_state(state)
    return out


@torch.no_grad()
def score(model, mode="learned"):
    tokens, targets, _ = test_puzzles()
    tokens, targets = tokens.to(DEVICE), targets.to(DEVICE)
    guess = model(tokens, mode).argmax(-1)
    asked = targets >= 0
    return (guess[asked] == targets[asked]).float().mean().item()


def found(picks, answer_pos):
    """Did a last-layer head read the block that holds the pair?"""
    return picks.gather(-1, (answer_pos // BLOCK)[..., None]).squeeze(-1)


@torch.no_grad()
def found_rate(model, mode="learned"):
    """Share of questions where the last layer read a block that holds the answer."""
    tokens, targets, answer_pos = test_puzzles()
    guess = model(tokens.to(DEVICE), mode).argmax(-1).cpu()[:, 2 * PAIRS:]
    picks = model.layers[-1].attn.picks[:, :, 2 * PAIRS:, :].cpu()        # (B, H, questions, blocks)
    hit = found(picks, answer_pos[:, None, :].expand(-1, HEADS, -1)).any(1)  # (B, questions)
    right = guess == targets[:, 2 * PAIRS:]
    return hit.float().mean().item(), right[hit].float().mean().item(), right[~hit].float().mean().item()


def name(tok):
    return f"k{tok}" if tok < N_KEYS else f"v{tok - N_KEYS}"


@torch.no_grad()
def show_questions(model, count=3):
    tokens, targets, answer_pos = test_puzzles(n=1, seed=7)
    guess = model(tokens.to(DEVICE)).argmax(-1).cpu()
    picks = model.layers[-1].attn.picks[0].cpu()                      # (H, T, blocks)
    nb = T // BLOCK
    for j in range(count):
        i = 2 * PAIRS + j
        ans_pos = answer_pos[0, j].item()
        pair_block, own_block = ans_pos // BLOCK, i // BLOCK
        print(f"\n  Question \"{name(tokens[0, i].item())} ?\"   The pair \"{name(tokens[0, ans_pos - 1].item())} "
              f"{name(tokens[0, ans_pos].item())}\" is in block {pair_block}.   MoBA answered "
              f"{name(guess[0, i].item())}: {'right' if guess[0, i] == targets[0, i] else 'wrong'}")
        print("    block:        " + "".join(f"{b % 10}" for b in range(nb)))
        print("    pair is in:   " + "".join("*" if b == pair_block else "." for b in range(nb)))
        for h in range(HEADS):
            row = "".join("@" if b == own_block else ("#" if picks[h, i, b] else ".") for b in range(nb))
            hit = "  <- found it" if picks[h, i, pair_block] else ""
            print(f"    head {h} reads: {row}{hit}")
    print("\n  * = block with the pair, @ = the question's own block (always read),")
    print("  # = the block that head picked, . = skipped")


# --- run ---------------------------------------------------------------------

title("1. THE PUZZLE")
tokens, targets, _ = make_puzzles(1)
print("  " + " ".join(name(t) for t in tokens[0, :12].tolist()) + "  ...  (96 pairs)")
print("  ... then questions: " + " ".join(name(t) + " ?" for t in tokens[0, 2 * PAIRS:2 * PAIRS + 6].tolist()) + "  ...")
print(f"\n  {T} tokens, cut into {T // BLOCK} blocks of {BLOCK}: blocks 0-9 hold the pairs, 10-11 the questions.")
print(f"  Guessing at random gets about {1 / N_VALUES:.1%} right.")
print(f"  Dense model: each question may read every earlier token (up to {T}).")
print(f"  MoBA model:  each token reads {TOPK} blocks = at most {TOPK * BLOCK} tokens.")

title(f"2. TRAINING BOTH FROM SCRATCH (running on {DEVICE})")
dense, moba = TinyModel(moba=False).to(DEVICE), TinyModel(moba=True).to(DEVICE)
knobs = sum(p.numel() for p in dense.parameters())
print(f"  Both models: {LAYERS} layers, {HEADS} heads, {knobs:,} knobs. MoBA adds no knobs.\n")
train(dense, "dense")
train(moba, "MoBA")

title("3. RESULTS ON 512 NEW PUZZLES")
d, m = score(dense), score(moba)
r, o = score(moba, mode="random"), score(moba, mode="own")
print(f"  Right answers:")
print(f"    dense (reads everything):                 {d:6.1%}")
print(f"    MoBA  (reads 2 of 12 blocks):              {m:6.1%}")
print(f"    same MoBA model, random picks:             {r:6.1%}")
print(f"    same MoBA model, own block only:           {o:6.1%}   (guessing: {1 / N_VALUES:.1%})")
hit, right_hit, right_miss = found_rate(moba)
rhit, _, _ = found_rate(moba, mode="random")
print(f"\n  How often a last-layer head picked the block holding the pair: {hit:.0%} (random picks: {rhit:.0%})")
print(f"    when one did:     right {right_hit:.0%} of the time")
print(f"    when none did:    right {right_miss:.0%} of the time")
print("  Right answers without the pair's block are not luck. In layer 1, every token also reads")
print("  one picked block and copies some of it into its notebook, so a pair can end up remembered")
print("  in other blocks too.")

title("4. WHICH BLOCKS DID MoBA READ?  (last layer, first 3 questions of one puzzle)")
show_questions(moba)
