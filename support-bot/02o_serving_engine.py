# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02o_serving_engine.py to watch a waiting chat join."""
import argparse
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.base import create_causal_mask

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: --chunk 40 reads more at once. --slots 6 forces eviction.
BLOCK, CHUNK, SLOTS = 16, 16, 12
CHATS = {
    "Maya": ("green", "What color? Use one short sentence."),
    "Leo": ("blue", "Write one sentence about the color and a second sentence about where to wear it."),
    "Cleo": ("red", "I am shopping for a gift. My sister likes bright colors. "
             "What color is the cap? Answer in one sentence."),
}


def prompt(tok, color, question):
    system = ("You work at a hat shop. Use the shop catalog to answer questions about "
              f"the cap. Keep answers brief and accurate. Shop catalog: CAP-741 is {color}.")
    messages = [dict(role="system", content=system), dict(role="user", content=question)]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


class Layer:
    """Read each row's own blocks. Mask left padding for unequal history lengths."""
    def __init__(self, store, index, capacity, offsets, rows):
        self.store, self.index, self.capacity = store, index, capacity
        self.offset = mx.array(offsets)
        self.longest = max(offsets)
        self.padding = self.longest - self.offset
        self.rows = rows

    def make_mask(self, n, return_array=False, **kwargs):
        return create_causal_mask(n, offset=self.longest, left_padding=self.padding, **kwargs)

    def update_and_fetch(self, keys, values):
        if self.store[self.index] is None:
            self.store[self.index] = tuple(
                mx.zeros((x.shape[1], self.capacity, x.shape[3]), dtype=x.dtype)
                for x in (keys, values)
            )
        k, v = self.store[self.index]
        n = keys.shape[2]
        for i, row in enumerate(self.rows):
            k[:, row[-n:], :] = keys[i]
            v[:, row[-n:], :] = values[i]
        return tuple(mx.stack([mx.take(x, row, axis=1) for row in self.rows]) for x in (k, v))


def serve(model, tok, chunk, slots):
    history = {name: prompt(tok, *args) for name, args in CHATS.items()}
    start = {name: len(ids) for name, ids in history.items()}
    waiting, active, tables = list(history), [], {}
    cached, refs = dict.fromkeys(history, 0), [0] * slots
    store = [None] * len(model.layers)
    pending, draining = None, False

    def release(name):
        active.remove(name)
        for slot in tables.pop(name):
            refs[slot] -= 1
        cached[name] = 0

    def run(names, n):
        offsets = [cached[name] for name in names]
        width = max(offsets) + n
        rows, inputs = [], []
        for name, pos in zip(names, offsets):
            end, table = pos + n, tables[name]
            while len(table) * BLOCK < end:
                slot = refs.index(0)
                refs[slot] = 1
                table.append(slot)
            assert all(refs[s] == 1 for s in table[pos // BLOCK:])
            ids = [table[i // BLOCK] * BLOCK + i % BLOCK for i in range(end)]
            rows.append(mx.array([0] * (width - end) + ids))
            inputs.append(history[name][pos:end])
            cached[name] = end
        layers = [Layer(store, i, slots * BLOCK, offsets, rows) for i in range(len(store))]
        scores = model(mx.array(inputs), cache=layers)[:, -1]
        label = "prefill" if pending in names else "decode"
        print(label, ", ".join(f"{a} {p+1}–{p+n}" for a, p in zip(names, offsets)))
        if pending in names and cached[pending] < len(history[pending]):
            mx.eval(scores)
            return
        for name, token in zip(names, mx.argmax(scores, axis=-1).tolist(), strict=True):
            solo = model(mx.array([history[name]]))[0, -1]
            assert token == mx.argmax(solo).item(), f"Mismatch for {name}"
            if token in tok.eos_token_ids:
                print("  ", name, "finished:", tok.decode(history[name][start[name]:]))
                release(name)
            else:
                print("  ", name, "picked", repr(tok.decode([token])))
                history[name].append(token)
                if len(history[name]) > start[name] + 64:
                    raise RuntimeError("Output limit reached")

    while waiting or active:
        if not active:
            draining = False
        if waiting and len(active) < 2 and pending is None and not draining:
            pending = waiting.pop(0)
            tables[pending] = []
            if active:
                other = active[0]
                limit = min(cached[other], start[other], start[pending] - 1)
                for end in range(BLOCK, limit + 1, BLOCK):
                    if history[other][:end] != history[pending][:end]:
                        break
                    slot = tables[other][end // BLOCK - 1]
                    tables[pending].append(slot)
                    refs[slot] += 1
                    cached[pending] = end
            active.append(pending)
            print("Admit", pending, "reusing", cached[pending], "positions")
        ready = [name for name in active if name != pending]
        n = min(chunk, len(history[pending]) - cached[pending]) if pending else 0
        # Budget for this round before writing anything. Keep the older chat on pressure.
        need = sum((cached[a] + (n if a == pending else 1) + BLOCK - 1) // BLOCK
                   - len(tables[a]) for a in active)
        if need > refs.count(0):
            if len(active) == 1:
                raise ValueError("One chat outgrew the entire pool. Increase --slots.")
            victim = active[-1]
            print("Preempt", victim, "and retain its token history")
            release(victim)
            waiting.insert(0, victim)
            pending, draining = None, True
            continue
        if pending:
            last = cached[pending] + n == len(history[pending])
            run([pending], n)
            if last:
                pending = None
                continue
        if ready:
            run(ready, 1)
    assert not any(refs) and not tables
    print("All picks and stops matched solo runs. All blocks released.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk", type=int, default=CHUNK)
    parser.add_argument("--slots", type=int, default=SLOTS)
    args = parser.parse_args()
    if min(args.chunk, args.slots) < 1:
        parser.error("Chunk size and pool size must be positive.")
    serve(*load(MODEL), args.chunk, args.slots)
