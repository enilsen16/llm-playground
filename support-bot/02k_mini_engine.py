# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02k_mini_engine.py --continuous to refill a two-slot batch."""
import argparse
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import BatchKVCache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: set LIMIT to 2, or ask about CAP-714 instead.
LIMIT = 6
PRODUCT = "CAP-741"


def prompt_ids(tokenizer, product, color="green", *, short=False):
    instruction = ("Reply with just one lowercase color word. No punctuation or extra text."
                   if short else "Answer in the format 'It is [color].' Omit quotes.")
    messages = [
        {"role": "system", "content": f"Shop catalog: CAP-714 is red. CAP-741 is {color}."},
        {"role": "user", "content": f"What color is {product}? {instruction}"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


@dataclass(frozen=True)
class Step:
    input_length: int
    token: int
    stop: bool
    cached_positions: int = 0
    request_id: int = 0


def generate(model, prompt, stops, limit, *, forget=False):
    """Yield one greedy decision at a time. Recompute every input position."""
    history = list(prompt)
    for _ in range(limit):
        scores = model(mx.array([history]))[0, -1, :]
        token = mx.argmax(scores).item()
        yield Step(len(history), token, token in stops)
        if token in stops:
            return
        if not forget:
            history.append(token)


@dataclass
class Batch:
    owners: list[int]
    inputs: mx.array
    cache: list[BatchKVCache]

    def keep(self, rows, picks):
        if len(rows) < len(self.owners):
            self.owners = [self.owners[row] for row in rows]
            picks = picks[rows]
            for layer in self.cache:
                layer.filter(rows)
        self.inputs = picks[:, None]

    def join(self, new):
        # Each row now has exactly one pending token, even at different offsets.
        self.owners.extend(new.owners)
        self.inputs = mx.concatenate([self.inputs, new.inputs], axis=0)
        for layer, incoming in zip(self.cache, new.cache, strict=True):
            layer.extend(incoming)


def generate_batch(model, prompts, stops, limit, *, capacity=None):
    """Prefill waiting requests in free slots, then decode active rows together."""
    if len({len(p) for p in prompts}) != 1 or not prompts[0]:
        raise ValueError("Use nonempty prompts of equal length for this batch.")
    if capacity is None:
        capacity = len(prompts)
    if capacity < 1:
        raise ValueError("Capacity must be positive.")
    if limit < 1:
        return
    remaining = [limit] * len(prompts)
    waiting = 0
    active = None
    while active is not None or waiting < len(prompts):
        free = capacity - (len(active.owners) if active else 0)
        if free and waiting < len(prompts):
            end = min(waiting + free, len(prompts))
            owners = list(range(waiting, end))
            batch = Batch(owners, mx.array(prompts[waiting:end]),
                          [BatchKVCache([0] * len(owners)) for _ in model.layers])
            waiting = end
        else:
            batch, active = active, None

        scores = model(batch.inputs, cache=batch.cache)[:, -1, :]
        picks = mx.argmax(scores, axis=-1)
        assert all(layer.size() == batch.cache[0].size() for layer in batch.cache)
        # Offset counts real positions in each row, excluding MLX's left padding.
        offsets = batch.cache[0].offset.tolist()
        steps = [Step(batch.inputs.shape[1], t, t in stops, pos, owner)
                 for owner, t, pos in zip(batch.owners, picks.tolist(), offsets, strict=True)]
        yield steps, scores

        keep = []
        for row, step in enumerate(steps):
            remaining[step.request_id] -= 1
            if not step.stop and remaining[step.request_id] > 0:
                keep.append(row)
        if keep:
            batch.keep(keep, picks)
            if active is None:
                active = batch
            else:
                active.join(batch)


def generate_cached(model, prompt, stops, limit):
    """One request is a batch of one."""
    for steps, _ in generate_batch(model, [prompt], stops, limit):
        yield steps[0]


def compare_compaction(model, tokenizer, limit, *, continuous=False):
    names = ["Maya", "Leo"]
    prompts = [prompt_ids(tokenizer, "CAP-741", "green", short=True),
               prompt_ids(tokenizer, "CAP-741", "blue")]
    if continuous:
        names.append("Cleo")
        prompts.append(prompt_ids(tokenizer, "CAP-741", "yellow"))
    stops = tokenizer.eos_token_ids
    solo = [list(generate(model, p, stops, limit)) for p in prompts]
    replies = [[] for _ in names]
    seen = [0] * len(names)
    shared_decode = False
    print("Call   Row   Request   KV positions   Input       Pick")
    batch = generate_batch(model, prompts, stops, limit, capacity=2)
    for call, (steps, _) in enumerate(batch, 1):
        if continuous and [s.request_id for s in steps] == [1, 2]:
            shared_decode = True
        for row, step in enumerate(steps, 1):
            owner = step.request_id
            ref = solo[owner][seen[owner]]
            assert step.input_length == (1 if seen[owner] else len(prompts[owner]))
            prev = repr(tokenizer.decode(replies[owner][-1:])) if seen[owner] else "prompt"
            seen[owner] += 1
            assert (step.token, step.stop) == (ref.token, ref.stop), "Solo pick changed"
            assert step.cached_positions == ref.input_length
            if not step.stop:
                replies[owner].append(step.token)
            pick = "<end>" if step.stop else repr(tokenizer.decode([step.token]))
            print(f"{call:4} {row:5}   {names[owner]:7} {step.cached_positions:12}   "
                  f"{prev:11} {pick}")
    assert seen == list(map(len, solo))
    if continuous and len(solo[0]) < len(solo[1]) and len(solo[2]) > 1:
        assert shared_decode, "Cleo should decode alongside Leo"
    for name, reply in zip(names, replies, strict=True):
        print(name, "received", repr(tokenizer.decode(reply)))
    print("Each request matched its solo run at every step.")


def compare_batch(model, tokenizer, limit):
    stops = tokenizer.eos_token_ids
    maya_scores = []
    for trial, leo_color in enumerate(("blue", "yellow")):
        colors = ("green", leo_color)
        prompts = [prompt_ids(tokenizer, "CAP-741", color) for color in colors]
        solo = [list(generate(model, p, stops, limit)) for p in prompts]
        batch = generate_batch(model, prompts, stops, limit)
        replies = [[], []]
        print(f"\nCAP-741 catalogs: Maya green, Leo {leo_color}")
        print("Call   KV per row   Maya picked   Leo picked")
        for i, ((steps, scores), a, b) in enumerate(zip(batch, *solo, strict=True)):
            for step, ref, reply in zip(steps, (a, b), replies, strict=True):
                assert (step.token, step.stop) == (ref.token, ref.stop), "Solo pick changed"
                assert step.cached_positions == ref.input_length
                if not step.stop:
                    reply.append(step.token)
            if trial == 0:
                maya_scores.append(scores[0])
            else:
                assert mx.array_equal(maya_scores[i], scores[0]).item(), "Maya's scores changed"
            picks = ["<end>" if s.stop else repr(tokenizer.decode([s.token])) for s in steps]
            print(f"{i+1:4} {steps[0].cached_positions:12}   {picks[0]:13} {picks[1]}")
        print("Maya:", tokenizer.decode(replies[0]), " Leo:", tokenizer.decode(replies[1]))
    print("All picks matched solo runs. Changing Leo's catalog left Maya's",
          f"{maya_scores[0].size:,} scores identical at each step.")


def compare_cache(model, tokenizer, prompt, limit):
    args = model, prompt, tokenizer.eos_token_ids, limit
    reference = list(generate(*args))
    cached = list(generate_cached(*args))
    print("Step   Full input   Cached input   KV after call   Both picked")
    visible = []
    for i, (full, fast) in enumerate(zip(reference, cached, strict=True), 1):
        assert (fast.token, fast.stop) == (full.token, full.stop), f"Pick {i} changed"
        assert fast.cached_positions == full.input_length == len(prompt) + i - 1
        assert fast.input_length == (len(prompt) if i == 1 else 1)
        pick = "<end>" if fast.stop else repr(tokenizer.decode([fast.token]))
        print(f"{i:4} {full.input_length:12} {fast.input_length:14} "
              f"{fast.cached_positions:15}   {pick}")
        if not fast.stop:
            visible.append(fast.token)
    print("Both replies:", tokenizer.decode(visible))
    print("Total input positions processed (full / cached):",
          sum(s.input_length for s in reference), "/", sum(s.input_length for s in cached))
    print("These counts exclude attention reads of earlier keys and values.")


def trace(model, tokenizer, prompt, *, forget):
    print("\n" + ("Broken loop" if forget else "Reference loop"))
    visible = []
    decisions = []
    reason = "output limit"
    for step in generate(model, prompt, tokenizer.eos_token_ids, LIMIT, forget=forget):
        seen = step.input_length - len(prompt)
        suffix = tokenizer.decode(visible[:seen]) if seen else ""
        decisions.append(step.token)
        if step.stop:
            reason, pick = "end token", "<end>"
        else:
            visible.append(step.token)
            pick = repr(tokenizer.decode([step.token]))
        print(f"{len(decisions)}. Read prompt + {suffix!r:<16} "
              f"({step.input_length} tokens) -> {pick}")
    print(f"Customer sees {tokenizer.decode(visible)!r}. Stopped by {reason}.")
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cache", action="store_true", help="compare KV reuse with the reference")
    modes.add_argument("--batch", action="store_true", help="check two independent catalog rows")
    modes.add_argument("--compact", action="store_true", help="remove a finished request mid-batch")
    modes.add_argument("--continuous", action="store_true", help="admit Cleo while Leo is active")
    args = parser.parse_args()
    if LIMIT < 1:
        raise ValueError("Choose a positive output limit.")
    model, tokenizer = load(MODEL)
    if args.compact or args.continuous:
        print(MODEL, mx.default_device())
        compare_compaction(model, tokenizer, LIMIT, continuous=args.continuous)
        return
    if args.batch:
        print(MODEL, mx.default_device())
        compare_batch(model, tokenizer, LIMIT)
        return
    prompt = prompt_ids(tokenizer, PRODUCT)
    print(MODEL, mx.default_device(), PRODUCT)
    if args.cache:
        compare_cache(model, tokenizer, prompt, LIMIT)
        return
    reference = trace(model, tokenizer, prompt, forget=False)
    broken = trace(model, tokenizer, prompt, forget=True)

    # Replay the reference in one causal pass. Each position predicts the next.
    replay = model(mx.array([prompt + reference[:-1]]))[0, len(prompt) - 1:, :]
    assert mx.argmax(replay, axis=-1).tolist() == reference, "Replay mismatch"
    assert broken == [reference[0]] * LIMIT, "Unexpected first token or early stop"
    print("Verified every reference pick and the repeated first pick.")


if __name__ == "__main__":
    main()
