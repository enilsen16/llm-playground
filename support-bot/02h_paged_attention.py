# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""One Qwen attention step over scattered KV blocks. Apple silicon, MLX."""
from math import ceil

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: try (3, 7, 1, 5), or remove a slot to run out of space.
FREE = (5, 1, 7, 3)  # One-based slot numbers. Even slots belong to other chats.
BLOCK = 16
ASK = "original"  # Try "current" to test the later correction.


def allocate(length, free):
    if len(set(free)) != len(free) or not set(free) <= {1, 3, 5, 7}:
        raise ValueError("Each free slot must be unique and available.")
    need = ceil(length / BLOCK)
    if need > len(free):
        raise ValueError(f"Need {need} blocks, only {len(free)} free. Queue this request.")
    return free[:need]


def scatter(tensor, table):
    # Model a seven-slot pool. Other customers' blocks are placeholders.
    shape = (*tensor.shape[:2], BLOCK, tensor.shape[-1])
    pool = [mx.zeros(shape, dtype=tensor.dtype)] * 7
    for i, slot in enumerate(table):
        piece = tensor[:, :, i*BLOCK:(i+1)*BLOCK, :]
        pool[slot-1] = mx.pad(piece, [(0, 0), (0, 0), (0, BLOCK-piece.shape[2]), (0, 0)])
    return mx.stack(pool)


def attend(query, keys, values, table, scale):
    # Group the query heads that share a KV head. Only one query position.
    q = query.reshape(1, keys.shape[1], -1, keys.shape[-1]).astype(mx.float32)
    key_pool, value_pool = scatter(keys, table), scatter(values, table)
    scores, parts = [], []
    for i, slot in enumerate(table):
        used = min(BLOCK, keys.shape[2] - i*BLOCK)
        k = key_pool[slot-1, :, :, :used, :]
        # Explicit float32 reductions avoid rounding tiny matrix products on Metal.
        scores.append(mx.sum(q[..., None, :] * k[:, :, None, :, :], axis=-1) * scale)
        parts.append(value_pool[slot-1, :, :, :used, :])
    # One softmax over the whole history. Never give padding an attention share.
    weights = mx.softmax(mx.concatenate(scores, axis=-1), axis=-1)
    mix = 0
    for i, v in enumerate(parts):
        shares = weights[..., i*BLOCK:(i+1)*BLOCK, None]
        mix = mix + mx.sum(shares * v[:, :, None, :, :], axis=-2)
    return mix.reshape(1, 1, -1).astype(query.dtype)


def last_step(model, token, cache, table):
    # Mirror Qwen2's final prompt step, changing only the attention calculation.
    x = model.model.embed_tokens(token)
    for layer, saved in zip(model.model.layers, cache, strict=True):
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_proj(h).reshape(1, a.n_heads, 1, -1)
        k = a.k_proj(h).reshape(1, a.n_kv_heads, 1, -1)
        v = a.v_proj(h).reshape(1, a.n_kv_heads, 1, -1)
        q = a.rope(q, offset=saved.offset)
        k = a.rope(k, offset=saved.offset)
        keys, values = saved.update_and_fetch(k, v)
        x = x + a.o_proj(attend(q, keys, values, table, a.scale))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.lm_head(model.model.norm(x))[0, 0]


def main():
    model, tokenizer = load(MODEL)
    messages = [
        {"role": "system", "content": "Answer with the lowercase color only."},
        {"role": "user", "content": "My original cap color was red."},
        {"role": "assistant", "content": "Understood."},
        {"role": "user", "content": f"Change my cap color to green. What is my {ASK} color?"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(text, add_special_tokens=False)
    table = allocate(len(ids), FREE)
    print(MODEL, mx.default_device(), len(ids), "prompt tokens")
    for i, slot in enumerate(table):
        print(f"  Positions {i*BLOCK+1}–{min(len(ids), (i+1)*BLOCK)} -> slot {slot}")
    print("Unused token spaces in last block:", len(table)*BLOCK - len(ids))
    print("Teaching implementation: scatter fresh blocks for each layer. No speed claim.")
    results = []
    for mode in ("Standard", "Paged"):
        cache = make_prompt_cache(model)
        model.model(mx.array([ids[:-1]]), cache=cache)
        token = mx.array([[ids[-1]]])
        if mode == "Standard":
            logits = model(token, cache=cache)[0, 0]
        else:
            logits = last_step(model, token, cache, table)
        probs = mx.softmax(logits.astype(mx.float32))
        answer = tokenizer.decode([mx.argmax(probs).item()])
        print(mode, "first pick:", repr(answer))
        results.append(probs)
        assert answer == {"original": "red", "current": "green"}[ASK]
    gap = mx.max(mx.abs(results[0] - results[1])).item()
    print(f"Largest probability difference: {100*gap:.6f} percentage points")
    assert gap < 0.005


if __name__ == "__main__":
    main()
