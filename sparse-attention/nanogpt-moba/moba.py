"""
MoBA (Mixture of Block Attention) for nanoGPT, plus rotary position embeddings.

Each query picks the top-k key blocks it should read and runs exact softmax
attention over only those tokens. The gate has no parameters: a block's score
is the query dotted with the mean of that block's keys. The query's own block
is always picked (with a causal mask inside it), future blocks never are.

Paper: https://arxiv.org/abs/2502.13189   Reference code: https://github.com/MoonshotAI/MoBA

Three gating modes:
- 'token' (the paper): every query picks its own blocks. Faithful, but neighboring
  queries pick different blocks, so a tiled kernel ends up running almost every tile.
- 'tile': all queries in a block share one choice, scored with the mean query of the
  previous block so no query sees the future. The kernel then runs only the picked
  tiles, which is what makes it fast. This is our variant, not the paper's method.
- 'recent': no choice at all. Each block reads itself and the topk-1 blocks just before
  it, a sliding window of blocks. It is the baseline that shows what the choice adds,
  with the same kernel and the same number of tokens read.

Three implementations compute the same thing:
- 'gather' ('tile' and 'recent' gating only): copies out the key blocks each query block picked and
  runs ordinary attention on them. Plain PyTorch, so it trains on any device (CUDA, MPS,
  CPU) and does only the sparse work: O(T * topk * block_size) time and memory.
- 'dense_mask': builds a (T, T) boolean mask and calls SDPA. Simple and runs anywhere,
  but uses O(T^2) memory, so it is only a correctness reference.
- 'flex': PyTorch FlexAttention with a BlockMask, so skipped tiles are never computed.
  It only saves time and memory under torch.compile on CUDA. Eager mode (CPU, MPS,
  compile=False) falls back to an unfused kernel that materializes all scores, and
  PyTorch has no flex backward pass on CPU or MPS, so training there needs 'dense_mask'.
'auto' picks 'gather' for 'tile' and 'recent' gating, else 'flex' on CUDA and 'dense_mask' elsewhere.
"""

import warnings

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
    HAS_FLEX = True
except ImportError:  # PyTorch < 2.5
    HAS_FLEX = False

# Eager flex is our CPU/MPS correctness path; its "unfused" warning is expected there.
warnings.filterwarnings("ignore", message=".*flex_attention called without torch.compile.*")


# -----------------------------------------------------------------------------
# rotary position embeddings

def rope_cos_sin(T, head_dim, device, base=10000.0):
    """cos/sin tables of shape (T, head_dim // 2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """Rotate (B, H, T, D) by position, pairing the two halves of the head dim."""
    T = x.size(-2)
    cos, sin = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


# -----------------------------------------------------------------------------
# gate

BLOCK_GATINGS = ('tile', 'recent')  # all queries in a block share one choice

def _pad_to_blocks(x, block_size):
    T = x.size(-2)
    pad = (-T) % block_size
    return F.pad(x, (0, 0, 0, pad)) if pad else x


@torch.no_grad()
def moba_select(q, k, block_size, topk, gating='token', per_block=False):
    """
    Returns sel: bool (B, H, T, n_blocks), True where query t reads key block j.
    With gating='tile' and per_block=True, returns the unexpanded (B, H, n_blocks, n_blocks).
    The top-k is a hard, non-differentiable choice. Keys still learn through the
    attention they take part in, as in the MoBA paper.
    """
    B, H, T, D = q.shape
    nb = (T + block_size - 1) // block_size
    if gating == 'recent':
        # Score each block by its index, so top-k keeps the most recent earlier blocks.
        q_block = torch.arange(nb, device=q.device)
        scores = q_block.float().expand(B, H, nb, nb).clone()
        return _top_blocks(scores, q_block, topk, gating, block_size, T, per_block)
    # Mean-pooled key per block. A partial last block only ever serves as the
    # "own block" of its queries, which is forced, so padding it is harmless.
    kc = _pad_to_blocks(k, block_size).view(B, H, nb, block_size, D).float().mean(dim=3)
    if gating == 'token':
        gate_q = q.float()  # (B, H, T, D): the n^2 / block_size gate cost
        q_block = torch.arange(T, device=q.device) // block_size
    elif gating == 'tile':
        # Block i is gated by the mean query of block i-1, which lies wholly in its past.
        # Block 0 has no earlier blocks to choose from, so its zero query never matters.
        qm = _pad_to_blocks(q, block_size).view(B, H, nb, block_size, D).float().mean(dim=3)
        gate_q = torch.cat([torch.zeros_like(qm[:, :, :1]), qm[:, :, :-1]], dim=2)  # (B, H, nb, D)
        q_block = torch.arange(nb, device=q.device)
    else:
        raise ValueError(f"unknown moba gating {gating!r}")
    scores = gate_q @ kc.transpose(-2, -1)
    return _top_blocks(scores, q_block, topk, gating, block_size, T, per_block)


def _top_blocks(scores, q_block, topk, gating, block_size, T, per_block):
    nb = scores.size(-1)
    blk = torch.arange(nb, device=scores.device)
    future = blk[None, :] > q_block[:, None]
    own = blk[None, :] == q_block[:, None]
    scores = scores.masked_fill(future, float('-inf')).masked_fill(own, float('inf'))

    k_eff = min(topk, nb)
    top_val, top_idx = scores.topk(k_eff, dim=-1)
    sel = torch.zeros_like(scores, dtype=torch.bool)
    # Early queries have fewer than k candidate blocks; topk then returns -inf picks, drop them.
    sel.scatter_(-1, top_idx, top_val > float('-inf'))
    if gating in BLOCK_GATINGS and not per_block:
        sel = sel.repeat_interleave(block_size, dim=2)[:, :, :T]
    return sel


# -----------------------------------------------------------------------------
# attention

def _dense_mask_attention(q, k, v, sel, block_size):
    T = q.size(-2)
    token_mask = sel.repeat_interleave(block_size, dim=-1)[..., :T]  # (B, H, T, T)
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    return F.scaled_dot_product_attention(q, k, v, attn_mask=token_mask & causal)


def _flex_attention(q, k, v, sel, block_size):
    B, H, T, D = q.shape
    nb = sel.size(-1)
    Tp = nb * block_size
    q, k, v = (_pad_to_blocks(t, block_size) for t in (q, k, v))
    sel = F.pad(sel, (0, 0, 0, Tp - T))  # padded queries read nothing

    # A (query tile, key block) pair is computed if any query in the tile picked that
    # block. mask_mod then applies each token's own choice and the causal mask inside it.
    tile_sel = sel.view(B, H, nb, block_size, nb).any(dim=3)
    kv_num_blocks = tile_sel.sum(-1, dtype=torch.int32)
    kv_indices = torch.argsort((~tile_sel).to(torch.int8), dim=-1, stable=True).to(torch.int32)

    def mask_mod(b, h, q_idx, kv_idx):
        return sel[b, h, q_idx, kv_idx // block_size] & (kv_idx <= q_idx)

    block_mask = BlockMask.from_kv_blocks(
        kv_num_blocks, kv_indices, BLOCK_SIZE=block_size, mask_mod=mask_mod, seq_lengths=(Tp, Tp))
    y = flex_attention(q, k, v, block_mask=block_mask)
    return y[..., :T, :]


def _gather_attention(q, k, v, sel_blocks, block_size, topk):
    B, H, T, D = q.shape
    nb, bs = sel_blocks.size(-1), block_size
    q, k, v = (_pad_to_blocks(t, bs).view(B, H, nb, bs, D) for t in (q, k, v))

    # Past blocks each query block picked (its own block is handled separately below).
    eye = torch.eye(nb, dtype=torch.bool, device=q.device)
    n_past = max(0, min(topk, nb) - 1)
    if n_past:
        past = sel_blocks & ~eye
        valid, idx = past.to(torch.int8).topk(n_past, dim=-1)  # (B, H, nb, n_past)
        flat = idx.reshape(B, H, nb * n_past, 1).expand(-1, -1, -1, bs * D)
        k_past = k.reshape(B, H, nb, bs * D).gather(2, flat).view(B, H, nb, n_past * bs, D)
        v_past = v.reshape(B, H, nb, bs * D).gather(2, flat).view(B, H, nb, n_past * bs, D)
        past_mask = valid.bool().repeat_interleave(bs, dim=-1)[:, :, :, None, :]  # (B, H, nb, 1, n_past*bs)
    else:
        k_past = v_past = q.new_zeros(B, H, nb, 0, D)
        past_mask = torch.zeros(B, H, nb, 1, 0, dtype=torch.bool, device=q.device)

    # Own block last, with a causal mask. Every query sees at least itself, so no row is empty.
    keys = torch.cat([k_past, k], dim=3)
    vals = torch.cat([v_past, v], dim=3)
    own_mask = torch.ones(bs, bs, dtype=torch.bool, device=q.device).tril()
    mask = torch.cat([past_mask.expand(-1, -1, -1, bs, -1), own_mask.expand(B, H, nb, bs, bs)], dim=-1)

    L = keys.size(3)
    y = F.scaled_dot_product_attention(
        q.reshape(B * H, nb, bs, D), keys.reshape(B * H, nb, L, D), vals.reshape(B * H, nb, L, D),
        attn_mask=mask.reshape(B * H, nb, bs, L))
    return y.view(B, H, nb * bs, D)[:, :, :T]


def resolve_impl(impl, device, gating='token'):
    if impl != 'auto':
        return impl
    if gating in BLOCK_GATINGS:
        return 'gather'
    return 'flex' if HAS_FLEX and device.type == 'cuda' else 'dense_mask'


def moba_attention(q, k, v, block_size=64, topk=8, impl='auto', gating='token'):
    """Causal MoBA attention on (B, H, T, D) tensors."""
    impl = resolve_impl(impl, q.device, gating)
    if impl == 'gather':
        assert gating in BLOCK_GATINGS, "moba_impl='gather' needs moba_gating='tile' or 'recent'"
        sel_blocks = moba_select(q, k, block_size, topk, gating, per_block=True)
        return _gather_attention(q, k, v, sel_blocks, block_size, topk)
    sel = moba_select(q, k, block_size, topk, gating)
    if impl == 'dense_mask':
        return _dense_mask_attention(q, k, v, sel, block_size)
    if impl == 'flex':
        assert HAS_FLEX, "moba_impl='flex' needs PyTorch >= 2.5"
        return _flex_attention(q, k, v, sel, block_size)
    raise ValueError(f"unknown moba impl {impl!r}")


@torch.no_grad()
def tile_density(q, k, block_size=64, topk=8, gating='token'):
    """Fraction of causal (query tile, key block) pairs the flex kernel computes."""
    sel = moba_select(q, k, block_size, topk, gating)
    B, H, T, nb = sel.shape
    sel = F.pad(sel, (0, 0, 0, nb * block_size - T))
    tiles = sel.view(B, H, nb, block_size, nb).any(dim=3).sum().item()
    causal_tiles = B * H * nb * (nb + 1) // 2
    return tiles / causal_tiles
