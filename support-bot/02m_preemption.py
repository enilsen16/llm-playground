# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02m_preemption.py to pause and rebuild a chat."""
import argparse

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import create_attention_mask

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: --slots 7 lets Leo wait with his cache. Try 3 to outgrow the pool.
BLOCK = 16
COLORS = {"Maya": "green", "Leo": "blue"}


class Pool:
    def __init__(self, slots, layers):
        self.free = list(range(1, slots + 1))
        self.capacity = BLOCK * slots
        self.storage = [None] * layers
        self.tables = {}

    def reserve(self, name, length):
        if length > self.capacity:
            raise ValueError(f"{name} needs {length} positions but the pool holds {self.capacity}.")
        table = self.tables.get(name, [])
        need = (length + BLOCK - 1) // BLOCK - len(table)
        if need > len(self.free):
            return False
        self.tables[name] = table + self.free[:need]
        del self.free[:need]
        return True

    def release(self, name):
        self.free.extend(self.tables.pop(name))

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
        {"role": "system", "content": f"Shop catalog: CAP-741 is {color}."},
        {"role": "user", "content": "What color is CAP-741? Answer in the format "
         "'It is [color].' Omit quotes."},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def serve(model, tok, slots):
    pool = Pool(slots, len(model.layers))
    history = {name: prompt(tok, color) for name, color in COLORS.items()}
    start = {name: len(ids) for name, ids in history.items()}
    cached = {name: 0 for name in history}
    active, paused, done = list(history), [], {}
    processed = 0
    while active or paused:
        if not active:
            name = paused.pop()
            active.append(name)
            print("Resume", name, "from", len(history[name]), "saved token IDs.")

        # Group rows with matching history lengths and offsets in this small demo.
        batch = []
        batch_shape = None
        for name in active:
            shape = (cached[name], len(history[name]))
            if batch_shape is not None and shape != batch_shape:
                continue
            if pool.reserve(name, len(history[name])):
                batch.append(name)
                batch_shape = shape
            else:
                print(name, "needs another block at", cached[name], "cached positions.")
        if not batch:
            # Retain the tokens. Yield the newest resident's blocks to the older request.
            name = next(n for n in reversed(active) if n in pool.tables)
            print("Blocked:", pool.tables, "cached:", cached)
            print("Pause", name, "and release", pool.tables[name], "while keeping",
                  repr(tok.decode(history[name][start[name]:])))
            active.remove(name)
            paused.append(name)
            pool.release(name)
            cached[name] = 0
            continue

        offset, length = batch_shape
        rows = [mx.array(pool.positions(n, length)) for n in batch]
        views = [LayerView(pool, i, offset, rows) for i in range(len(model.layers))]
        inputs = mx.array([history[n][offset:] for n in batch])
        scores = model(inputs, cache=views)[:, -1, :]
        picks = mx.argmax(scores, axis=-1).tolist()
        processed += len(batch) * (length - offset)
        for name, token in zip(batch, picks, strict=True):
            # Check every pick outside the pool against an uncached solo call.
            solo = model(mx.array([history[name]]))[0, -1]
            assert token == mx.argmax(solo).item(), f"{name}'s pick changed"
            cached[name] = length
            end = token in tok.eos_token_ids
            print(name, pool.tables[name], f"{offset} -> {length}",
                  "picked", "<end>" if end else repr(tok.decode([token])))
            if end:
                done[name] = tok.decode(history[name][start[name]:])
                active.remove(name)
                pool.release(name)
                cached[name] = 0
            else:
                history[name].append(token)
                if len(history[name]) > start[name] + 32:
                    raise RuntimeError("Output limit reached.")
    assert not pool.tables and sorted(pool.free) == list(range(1, slots + 1))
    print("Replies:", done)
    print("Positions processed:", processed, "including reprocessed:", processed - sum(map(len, history.values())))
    return done, processed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, choices=range(3, 9), default=6)
    args = parser.parse_args()
    model, tok = load(MODEL)
    print(MODEL, mx.default_device(), args.slots, "blocks of", BLOCK)
    serve(model, tok, args.slots)
