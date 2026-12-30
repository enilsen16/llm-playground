# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02n_prefix_blocks.py to compare private and shared KV blocks."""
import argparse

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import create_attention_mask

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: try --slots 8 to remove the need for preemption.
BLOCK = 16
COLORS = {"Maya": "green", "Leo": "blue"}


class Pool:
    def __init__(self, slots, layers):
        self.free = list(range(1, slots + 1))
        self.capacity = BLOCK * slots
        self.storage = [None] * layers
        self.tables = {}
        self.refs = [0] * (slots + 1)

    def reserve(self, name, length):
        if length > self.capacity:
            raise ValueError(f"{name} needs {length} positions but the pool holds {self.capacity}.")
        table = self.tables.get(name, [])
        need = (length + BLOCK - 1) // BLOCK - len(table)
        if need > len(self.free):
            return False
        self.tables[name] = table + self.free[:need]
        for slot in self.free[:need]:
            self.refs[slot] += 1
        del self.free[:need]
        return True

    def release(self, name):
        for slot in self.tables.pop(name):
            self.refs[slot] -= 1
            if self.refs[slot] == 0:
                self.free.append(slot)

    def positions(self, name, length):
        table = self.tables[name]
        return [(table[i // BLOCK] - 1) * BLOCK + i % BLOCK for i in range(length)]


class LayerView:
    """One table per row. Gather live positions only for ordinary MLX attention."""
    def __init__(self, pool, layer, offset, rows):
        self.pool, self.layer, self.offset, self.rows = pool, layer, offset, rows

    def make_mask(self, n, **kwargs):
        return create_attention_mask(n, offset=self.offset, **kwargs)

    def update_and_fetch(self, keys, values):
        store = self.pool.storage
        if store[self.layer] is None:
            store[self.layer] = tuple(
                mx.zeros((x.shape[1], self.pool.capacity, x.shape[3]), dtype=x.dtype)
                for x in (keys, values)
            )
        k, v = store[self.layer]
        for i, row in enumerate(self.rows):
            k[:, row[self.offset:], :] = keys[i]
            v[:, row[self.offset:], :] = values[i]
        return tuple(mx.stack([mx.take(x, row, axis=1) for row in self.rows]) for x in (k, v))


def prompt(tok, color):
    messages = [
        {"role": "system", "content": "You work at a hat shop. Answer in the format "
         f"'It is [color].' Omit quotes. Shop catalog: CAP-741 is {color}."},
        {"role": "user", "content": "Color?"},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def serve(model, tok, slots, share):
    pool = Pool(slots, len(model.layers))
    history = {n: prompt(tok, c) for n, c in COLORS.items()}
    start = {n: len(ids) for n, ids in history.items()}
    active, paused, done = list(history), [], {}
    matched = 0
    for a, b in zip(*history.values()):
        if a != b:
            break
        matched += 1
    # Leave the final input token for the call that scores the first reply.
    shared = min(matched, min(start.values()) - 1) // BLOCK * BLOCK if share else 0
    print(f"\n{matched} matching positions. Sharing {shared} in {shared // BLOCK} blocks.")

    def forward(names, offset, length):
        assert all(pool.refs[s] == 1 for n in names for s in pool.tables[n][offset // BLOCK:])
        rows = [mx.array(pool.positions(n, length)) for n in names]
        views = [LayerView(pool, i, offset, rows) for i in range(len(model.layers))]
        return model(mx.array([history[n][offset:length] for n in names]), cache=views)

    if shared:
        first, second = active
        pool.reserve(first, shared)  # The empty pool can hold any one supported prompt.
        mx.eval(forward([first], 0, shared))
        pool.tables[second] = pool.tables[first].copy()
        for slot in pool.tables[second]:
            pool.refs[slot] += 1
    cached = dict.fromkeys(active, shared)
    processed = shared
    while active or paused:
        if not active:
            active.append(paused.pop())
        batch, batch_shape = [], None
        for name in active:
            shape = cached[name], len(history[name])
            if batch and shape != batch_shape:
                continue
            if pool.reserve(name, len(history[name])):
                batch.append(name)
                batch_shape = shape
        if not batch:
            victim = next(n for n in reversed(active) if n in pool.tables)
            print("Preempt", victim, "at", cached[victim], "positions")
            active.remove(victim)
            paused.append(victim)
            pool.release(victim)
            cached[victim] = 0
            continue

        offset, length = batch_shape
        print("Processing", offset + 1, "to", length, "for", batch, "tables", pool.tables)
        scores = forward(batch, offset, length)[:, -1, :]
        processed += len(batch) * (length - offset)
        for name, token in zip(batch, mx.argmax(scores, axis=-1).tolist(), strict=True):
            solo = model(mx.array([history[name]]))[0, -1]
            assert token == mx.argmax(solo).item(), f"{name}'s pick changed"
            cached[name] = length
            if token in tok.eos_token_ids:
                done[name] = tok.decode(history[name][start[name]:])
                active.remove(name)
                pool.release(name)
                print(name, "finished. Readers per slot:", pool.refs[1:])
            else:
                history[name].append(token)
                if len(history[name]) > start[name] + 32:
                    raise RuntimeError("Output limit reached.")
    assert not any(pool.refs) and sorted(pool.free) == list(range(1, slots + 1))
    print("Positions processed:", processed, "Replies:", done)
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, choices=range(4, 9), default=6)
    args = parser.parse_args()
    model, tok = load(MODEL)
    private = serve(model, tok, args.slots, False)
    shared = serve(model, tok, args.slots, True)
    assert private == shared
