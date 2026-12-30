# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02l_block_pool.py on Apple silicon. Try --slots 8."""
import argparse

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import create_attention_mask

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
BLOCK = 16


class Pool:
    """Each numbered slot reserves the same 16 positions in every layer."""
    def __init__(self, slots, layers):
        self.capacity = slots * BLOCK
        self.free = list(range(1, slots + 1))
        self.tables = {}
        self.lengths = {}
        self.storage = [None] * layers

    def reserve(self, name, count):
        """Claim all the needed blocks or change nothing."""
        if count < 1:
            raise ValueError("Expected at least one input token.")
        old = self.lengths.get(name, 0)
        table = self.tables.get(name, [])
        extra = (old + count + BLOCK - 1) // BLOCK - len(table)
        if extra > len(self.free):
            return None
        table = self.tables[name] = table + self.free[:extra]
        del self.free[:extra]
        self.lengths[name] = old + count
        # Only live positions go to attention, even in a reused final block.
        indices = mx.array([(table[i // BLOCK] - 1) * BLOCK + i % BLOCK
                            for i in range(old + count)])
        return [LayerView(self, layer, old, indices) for layer in range(len(self.storage))]

    def release(self, name):
        self.free.extend(self.tables.pop(name))
        del self.lengths[name]


class LayerView:
    """Write to scattered slots, then gather this chat for standard MLX attention."""
    def __init__(self, pool, layer, offset, indices):
        self.pool, self.layer = pool, layer
        self.offset, self.indices = offset, indices

    def make_mask(self, n, **kwargs):
        return create_attention_mask(n, offset=self.offset, **kwargs)

    def update_and_fetch(self, keys, values):
        store = self.pool.storage
        if store[self.layer] is None:
            store[self.layer] = tuple(
                mx.zeros((1, x.shape[1], self.pool.capacity, x.shape[3]), dtype=x.dtype)
                for x in (keys, values)
            )
        k, v = store[self.layer]
        new = self.indices[self.offset:]
        k[:, :, new, :] = keys
        v[:, :, new, :] = values
        return mx.take(k, self.indices, axis=2), mx.take(v, self.indices, axis=2)


def prompt(tokenizer, name):
    color, instruction = {
        "Leo": ("blue", "Answer in the format 'It is [color].' Omit quotes."),
        "Maya": ("green", "Please answer in a full sentence."),
    }[name]
    messages = [
        {"role": "system", "content": f"Shop catalog: CAP-714 is red. CAP-741 is {color}."},
        {"role": "user", "content": f"What color is CAP-741? {instruction}"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, choices=(7, 8), default=7)
    slots = parser.parse_args().slots
    model, tok = load(MODEL)
    pool = Pool(slots, len(model.layers))
    prompts = {name: prompt(tok, name) for name in ("Leo", "Maya")}
    replies = {name: [] for name in prompts}
    print(MODEL, mx.default_device(), slots, "blocks of", BLOCK)

    def step(name, inputs):
        views = pool.reserve(name, len(inputs))
        if views is None:
            print(name, "waits at", pool.lengths.get(name, 0), "cached positions.")
            return None
        scores = model(mx.array([inputs]), cache=views)[0, -1]
        return mx.argmax(scores).item()

    # Alternate prompt chunks so the two block tables become interleaved.
    pending = {}
    for start in range(0, max(map(len, prompts.values())), BLOCK):
        for name, ids in prompts.items():
            piece = ids[start:start + BLOCK]
            if piece:
                pending[name] = step(name, piece)
                if pending[name] is None:
                    raise ValueError("Need enough blocks for both initial prompts.")
    print("After prefill:", pool.tables, pool.lengths, "free:", pool.free)
    assert pool.lengths == {"Leo": 55, "Maya": 48}
    waited = set()
    for _ in range(32):
        advanced = False
        for name in ("Maya", "Leo"):
            if name not in pending:
                continue
            token = pending[name]
            done = token in tok.eos_token_ids
            if not done:
                pick = step(name, [token])
                if pick is None:
                    waited.add(name)
                    continue
            advanced = True
            # The uncached reference is only a correctness check, outside our pool.
            history = prompts[name] + replies[name]
            expected = mx.argmax(model(mx.array([history]))[0, -1]).item()
            assert token == expected, f"{name}'s pick changed"
            if done:
                print(name, "finished:", tok.decode(replies[name]), "releases", pool.tables[name])
                pool.release(name)
                del pending[name]
                continue
            replies[name].append(token)
            pending[name] = pick
            print(name, "processed", repr(tok.decode([token])), "at", pool.lengths[name],
                  "in slot", pool.tables[name][-1])
        if not pending:
            break
        if not advanced:
            raise RuntimeError("All remaining requests need another block.")
    assert waited == ({"Maya"} if slots == 7 else set())
    assert not pending and sorted(pool.free) == list(range(1, slots + 1))
    print("All picks matched full recomputation. All slots returned.")


if __name__ == "__main__":
    main()
