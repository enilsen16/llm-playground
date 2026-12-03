"""
Tests for moba.py. Each test names the property it pins.
Run: .venv/bin/python -m pytest tests -q
"""
import os, sys
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moba import moba_select, moba_attention, rope_cos_sin, apply_rope, tile_density
from model import GPT, GPTConfig

torch.manual_seed(0)
B, H, D = 2, 3, 16
GATINGS = ["token", "tile", "recent"]


def qkv(T, device='cpu'):
    return [torch.randn(B, H, T, D, device=device) for _ in range(3)]


def blocks_of(T, bs):
    return (T + bs - 1) // bs


# --- selection ---------------------------------------------------------------

@pytest.mark.parametrize("T,bs,k", [(256, 32, 3), (200, 32, 2), (64, 64, 4)])
def test_selection_always_has_current_block_and_at_most_k(T, bs, k):
    """Pins MoBA's gate: own block always chosen, never more than top-k blocks."""
    q, key, _ = qkv(T)
    sel = moba_select(q, key, bs, k)
    nb = blocks_of(T, bs)
    assert sel.shape == (B, H, T, nb)
    own = torch.arange(T) // bs
    assert sel[..., torch.arange(T), own].all()
    assert (sel.sum(-1) <= k).all()


def test_selection_never_picks_future_blocks():
    """Pins causality of the gate: a query only picks blocks at or before its own."""
    T, bs, k = 256, 32, 4
    q, key, _ = qkv(T)
    sel = moba_select(q, key, bs, k)
    own = (torch.arange(T) // bs)[:, None]
    future = torch.arange(blocks_of(T, bs))[None, :] > own
    assert not sel[..., future].any()


def test_selection_fills_k_when_enough_past_blocks():
    """Pins that late queries use their whole budget instead of fewer blocks."""
    T, bs, k = 256, 32, 3
    q, key, _ = qkv(T)
    sel = moba_select(q, key, bs, k)
    late = torch.arange(T) >= (k - 1) * bs
    assert (sel[..., late, :].sum(-1) == k).all()


def test_selection_picks_highest_scoring_past_block():
    """Pins the gate score: query dot mean-pooled block key picks the planted block."""
    T, bs, k = 128, 32, 2
    q = torch.zeros(1, 1, T, D)
    key = torch.zeros(1, 1, T, D)
    q[..., 0] = 1.0
    key[..., 32:64, 0] = 5.0  # block 1 has the largest centroid along dim 0
    sel = moba_select(q, key, bs, k)
    assert sel[0, 0, 100, 1] and sel[0, 0, 100, 3]  # planted block + own block
    assert sel[0, 0, 100].sum() == 2


@pytest.mark.parametrize("gating", GATINGS)
def test_selection_is_causal(gating):
    """Pins that the gate itself ignores future tokens, including later tokens in the same block."""
    T, bs, cut = 256, 32, 150
    q, k, _ = qkv(T)
    s1 = moba_select(q, k, bs, 3, gating)
    q2, k2 = q.clone(), k.clone()
    q2[..., cut:, :] += 10 * torch.randn_like(q2[..., cut:, :])
    k2[..., cut:, :] += 10 * torch.randn_like(k2[..., cut:, :])
    s2 = moba_select(q2, k2, bs, 3, gating)
    assert torch.equal(s1[..., :cut, :], s2[..., :cut, :])


def test_tile_gating_shares_one_choice_per_block():
    """Pins the tile mode: every query in a block reads the same key blocks."""
    T, bs = 256, 32
    q, k, _ = qkv(T)
    sel = moba_select(q, k, bs, 3, 'tile').view(B, H, T // bs, bs, -1)
    assert (sel == sel[:, :, :, :1]).all()


def test_tile_gating_kernel_runs_only_picked_tiles():
    """Pins why tile mode exists: kernel work equals the exact top-k budget, unlike token mode."""
    T, bs, k = 1024, 64, 4
    q, key, _ = qkv(T)
    nb = T // bs
    exact = sum(min(k, j + 1) for j in range(nb)) / (nb * (nb + 1) // 2)
    assert tile_density(q, key, bs, k, 'tile') == pytest.approx(exact)
    assert tile_density(q, key, bs, k, 'token') > exact + 0.2


@pytest.mark.parametrize("T,bs,k", [(256, 32, 3), (200, 32, 2), (64, 64, 4)])
def test_recent_gating_reads_own_block_and_the_blocks_just_before(T, bs, k):
    """Pins the sliding-window baseline: block i reads blocks max(0, i-k+1) .. i, whatever q and k hold."""
    q, key, _ = qkv(T)
    sel = moba_select(q, key, bs, k, 'recent', per_block=True)
    nb = blocks_of(T, bs)
    i = torch.arange(nb)
    want = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < k)
    assert torch.equal(sel, want.expand(B, H, nb, nb))


# --- attention ---------------------------------------------------------------

IMPLS = [("dense_mask", "token"), ("flex", "token"), ("dense_mask", "tile"), ("flex", "tile"), ("gather", "tile"),
         ("dense_mask", "recent"), ("gather", "recent")]


@pytest.mark.parametrize("impl,gating", IMPLS)
@pytest.mark.parametrize("T", [256, 200])
def test_full_budget_equals_dense_causal(impl, T, gating):
    """Pins masking correctness: with top-k >= #blocks, MoBA is exact causal attention."""
    bs = 32
    q, k, v = qkv(T)
    y = moba_attention(q, k, v, block_size=bs, topk=blocks_of(T, bs), impl=impl, gating=gating)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("impl,gating", [i for i in IMPLS if i[0] != "dense_mask"])
@pytest.mark.parametrize("topk", [1, 2, 3])
@pytest.mark.parametrize("T", [256, 200])
def test_fast_paths_match_dense_mask_when_sparse(T, topk, impl, gating):
    """Pins that the fast paths compute the same sparse attention as the reference."""
    bs = 32
    q, k, v = qkv(T)
    a = moba_attention(q, k, v, block_size=bs, topk=topk, impl="dense_mask", gating=gating)
    b = moba_attention(q, k, v, block_size=bs, topk=topk, impl=impl, gating=gating)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_compiled_flex_matches_dense_mask_on_cuda():
    """Pins the fused kernel: compiled flex on CUDA gives the reference result."""
    T, bs, topk = 1024, 64, 4
    q, k, v = qkv(T, 'cuda')
    f = torch.compile(lambda a, b, c: moba_attention(a, b, c, block_size=bs, topk=topk, impl="flex"))
    ref = moba_attention(q, k, v, block_size=bs, topk=topk, impl="dense_mask")
    torch.testing.assert_close(f(q, k, v), ref, atol=2e-3, rtol=2e-3)


def test_sparse_attention_differs_from_dense():
    """Pins that the sparse path actually drops blocks (guards against a silent dense fallback)."""
    T, bs = 256, 32
    q, k, v = qkv(T)
    y = moba_attention(q, k, v, block_size=bs, topk=2, impl="dense_mask")
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert (y - ref).abs().max() > 1e-3


@pytest.mark.parametrize("impl,gating", IMPLS)
def test_attention_is_causal(impl, gating):
    """Pins no future leak: changing later tokens leaves earlier outputs unchanged.
    cut=150 sits mid-block, so tile gating must not use its own block's later queries."""
    T, bs, cut = 256, 32, 150
    q, k, v = qkv(T)
    y1 = moba_attention(q, k, v, block_size=bs, topk=2, impl=impl, gating=gating)
    q2, k2, v2 = (t.clone() for t in (q, k, v))
    for t in (q2, k2, v2):
        t[..., cut:, :] = torch.randn_like(t[..., cut:, :])
    y2 = moba_attention(q2, k2, v2, block_size=bs, topk=2, impl=impl, gating=gating)
    torch.testing.assert_close(y1[..., :cut, :], y2[..., :cut, :], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("impl,gating", [
    ("dense_mask", "token"),
    ("gather", "tile"),
    pytest.param("flex", "token", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                           reason="PyTorch has no flex backward on CPU/MPS")),
])
def test_gradients_flow_to_qkv(impl, gating):
    """Pins trainability: q, k and v all receive gradients."""
    T, bs = 128, 32
    dev = 'cuda' if impl == 'flex' else 'cpu'
    q, k, v = (t.requires_grad_() for t in qkv(T, dev))
    moba_attention(q, k, v, block_size=bs, topk=2, impl=impl, gating=gating).sum().backward()
    for t in (q, k, v):
        assert t.grad is not None and t.grad.abs().sum() > 0


def test_gather_gradients_match_dense_mask():
    """Pins that training through 'gather' gives the reference gradients, not just outputs."""
    T, bs = 200, 32
    base = qkv(T)
    grads = []
    for impl in ("dense_mask", "gather"):
        q, k, v = (t.clone().requires_grad_() for t in base)
        (moba_attention(q, k, v, block_size=bs, topk=2, impl=impl, gating="tile") ** 2).sum().backward()
        grads.append([t.grad for t in (q, k, v)])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
def test_gather_on_mps_matches_cpu():
    """Pins the Apple GPU path used for training on a Mac."""
    T, bs = 256, 32
    q, k, v = qkv(T)
    cpu = moba_attention(q, k, v, block_size=bs, topk=3, impl="gather", gating="tile")
    mps = moba_attention(*(t.to('mps') for t in (q, k, v)), block_size=bs, topk=3, impl="gather", gating="tile")
    torch.testing.assert_close(cpu, mps.cpu(), atol=1e-4, rtol=1e-4)


# --- rope --------------------------------------------------------------------

def test_rope_scores_depend_only_on_relative_position():
    """Pins RoPE: q.k after rotation depends on distance, not absolute position."""
    T = 64
    cos, sin = rope_cos_sin(T, D, torch.device('cpu'))
    q = torch.randn(1, 1, 1, D).expand(1, 1, T, D)
    k = torch.randn(1, 1, 1, D).expand(1, 1, T, D)
    qr, kr = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    s1 = (qr[..., 10, :] * kr[..., 5, :]).sum()
    s2 = (qr[..., 40, :] * kr[..., 35, :]).sum()
    torch.testing.assert_close(s1, s2, atol=1e-4, rtol=1e-4)


# --- model -------------------------------------------------------------------

def tiny(**kw):
    cfg = dict(block_size=256, vocab_size=64, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=False)
    cfg.update(kw)
    return GPT(GPTConfig(**cfg))


@pytest.mark.parametrize("attn", ["dense", "moba"])
def test_model_forward_backward(attn):
    """Pins that both attention modes train end to end with RoPE."""
    m = tiny(pos_emb='rope', attn=attn, moba_block_size=32, moba_topk=2)
    x = torch.randint(0, 64, (2, 256))
    _, loss = m(x, x)
    loss.backward()
    assert torch.isfinite(loss)


def test_model_moba_full_budget_equals_dense_model():
    """Pins model wiring: same weights, full top-k -> same logits as dense attention."""
    torch.manual_seed(1)
    dense = tiny(pos_emb='rope', attn='dense')
    moba = tiny(pos_emb='rope', attn='moba', moba_block_size=32, moba_topk=8, moba_impl='dense_mask',
                moba_gating='tile')
    moba.load_state_dict(dense.state_dict())
    x = torch.randint(0, 64, (2, 256))
    torch.testing.assert_close(dense(x, x)[1], moba(x, x)[1], atol=1e-5, rtol=1e-5)


def test_learned_dense_default_is_unchanged_gpt2_shape():
    """Pins backward compatibility: defaults keep GPT-2's learned position table."""
    m = tiny()
    assert hasattr(m.transformer, 'wpe')
    assert m.config.attn == 'dense' and m.config.pos_emb == 'learned'
