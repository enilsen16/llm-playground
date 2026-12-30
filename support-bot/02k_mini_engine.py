# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02k_mini_engine.py --chunked to interleave prefill and decode."""
import argparse
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import BatchKVCache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: set LIMIT to 2, or ask about CAP-714 instead.
LIMIT = 6
PRODUCT = "CAP-741"


def encode(tokenizer, question, color, extra=""):
    messages = [
        {"role": "system", "content": f"Shop catalog: {extra}CAP-714 is red. CAP-741 is {color}."},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def prompt_ids(tokenizer, product, color="green", *, short=False, extra=""):
    instruction = ("Reply with just one lowercase color word. No punctuation or extra text."
                   if short else "Answer in the format 'It is [color].' Omit quotes.")
    return encode(tokenizer, f"What color is {product}? {instruction}", color, extra)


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


def generate_batch(model, prompts, stops, limit, *, capacity=None, chunk=None, on_chunk=None):
    """Prefill waiting requests in free slots, then decode active rows together."""
    if not prompts or not all(prompts):
        raise ValueError("Use nonempty prompts.")
    if chunk is not None and chunk < 1:
        raise ValueError("Chunk size must be positive.")
    if capacity is None:
        capacity = len(prompts)
    if capacity < 1:
        raise ValueError("Capacity must be positive.")
    if limit < 1:
        return
    remaining = [limit] * len(prompts)
    waiting = 0
    active = pending = None
    while active or pending or waiting < len(prompts):
        free = capacity - (len(active.owners) if active else 0)
        if pending is None and free and waiting < len(prompts):
            end = min(waiting + free, len(prompts))
            owners = list(range(waiting, end))
            incoming = prompts[waiting:end]
            if len({len(p) for p in incoming}) != 1:
                raise ValueError("Prompts admitted together must have equal lengths.")
            pending = Batch(owners, mx.array(incoming),
                            [BatchKVCache([0] * len(owners)) for _ in model.layers])
            waiting = end

        # An unfinished prompt updates its own KV rows without picking a reply token.
        if pending and chunk and pending.inputs.shape[1] > chunk:
            model(pending.inputs[:, :chunk], cache=pending.cache)
            mx.eval([layer.keys_and_values() for layer in pending.cache])
            pending.inputs = pending.inputs[:, chunk:]
            if on_chunk:
                on_chunk(pending.owners, pending.cache[0].size())
            if not active:
                continue
            # Give the other customers one decode turn before the next chunk.
            batch, active = active, None
        elif pending:
            batch, pending = pending, None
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


def compare_chunks(model, tokenizer, chunk=128, trials=5):
    extra = "".join(f"HAT-{100+i} is white.\n" for i in range(128))
    prompts = [
        prompt_ids(tokenizer, "CAP-741", short=True),
        encode(tokenizer, "Repeat exactly: Fold the blue scarf in half, wrap it in "
               "tissue paper, and put it in the box.", "blue"),
        prompt_ids(tokenizer, "CAP-741", "yellow", extra=extra),
    ]
    stops, limit = tokenizer.eos_token_ids, 48
    reference = [list(generate(model, p, stops, limit)) for p in prompts]
    for name, prompt, trace in zip(("Maya", "Leo", "Cleo"), prompts, reference, strict=True):
        assert trace[-1].stop, "Increase the output limit."
        print(name, len(prompt), "input tokens:", tokenizer.decode([s.token for s in trace[:-1]]))

    def run(size):
        progress, seen, times = [], [0, 0, 0], [[], [], []]

        def record(owners, offset):
            if 2 in owners:
                progress.append((offset, len(times[1])))

        stream = generate_batch(model, prompts, stops, limit, capacity=2,
                                chunk=size, on_chunk=record)
        mx.synchronize()
        for steps, _ in stream:
            now = perf_counter()
            for step in steps:
                r = step.request_id
                ref = reference[r][seen[r]]
                assert (step.token, step.stop) == (ref.token, ref.stop)
                assert step.cached_positions == ref.input_length
                if r == 2 and seen[r] == 0:
                    record([2], step.cached_positions)
                seen[r] += 1
                if not step.stop:
                    times[r].append(now)
        assert seen == list(map(len, reference))
        n = len(prompts[2])
        width = size or n
        assert [p for p, _ in progress] == [*range(width, n, width), n]
        # Maya and Leo start together. Cleo enters when Maya stops.
        admitted = len(reference[0])
        assert [count for _, count in progress] == [
            min(admitted + i, len(times[1])) for i in range(len(progress))
        ], "Leo missed a turn between chunks"
        leo = times[1][admitted - 1:]
        gap = max(b - a for a, b in zip(leo, leo[1:]))
        first = times[2][0] - leo[0]
        return gap * 1000, first * 1000, progress

    runs = {None: [], chunk: []}
    for trial in range(trials + 1):
        for size in ((None, chunk) if trial % 2 == 0 else (chunk, None)):
            result = run(size)
            if trial:  # Warm each schedule once before recording timings.
                runs[size].append(result)
    print(f"All decisions matched solo runs. Medians of {trials} trials from Cleo's admission.")
    for size, samples in runs.items():
        gaps, waits, traces = zip(*samples)
        print("Chunk size:", size or "whole prompt")
        print("(Cleo positions cached, Leo tokens shown):", traces[0])
        print(f"Leo's longest gap {median(gaps):.1f} ms | Cleo's first token {median(waits):.1f} ms")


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


def walkthrough(model, tokenizer):
    """Pause between processing and picking. Use only these two fictional chats."""
    prompts = [prompt_ids(tokenizer, "CAP-741", color) for color in ("green", "blue")]
    stops = tokenizer.eos_token_ids
    references = [[s.token for s in generate(model, p, stops, 10)] for p in prompts]
    assert references[0][:2] == references[1][:2]
    assert references[0][2] != references[1][2]

    for source, name in ((1, "Leo"), (0, "Maya")):
        print(f"\nLeo's screen. After two picks, keep {name}'s KV row.")
        batch = Batch([0, 1], mx.array(prompts), [BatchKVCache([0, 0]) for _ in model.layers])
        visible = []
        for call, expected in enumerate(references[source], 1):
            inputs = batch.inputs
            prior = batch.cache[0].size()
            scores = model(inputs, cache=batch.cache)[:, -1, :]
            mx.eval(scores)
            cached = prior + inputs.shape[1]
            assert all(layer.size() == cached for layer in batch.cache)
            label = "prompt" if call == 1 else repr(tokenizer.decode(inputs[-1].tolist()))
            print(f"Process {label:10} KV positions {prior} -> {cached}")
            picks = mx.argmax(scores, axis=-1)
            token = picks[batch.owners.index(1)].item()
            assert token == expected
            if token in stops:
                print(f"Pick <end>       KV positions still {cached}. Stop.")
                break
            visible.append(token)
            print(f"Pick {tokenizer.decode([token])!r:13} KV positions still {cached}."
                  f" Screen: {tokenizer.decode(visible)!r}")
            if call == 2:
                assert visible == references[1][:2]
                assert picks[0].item() == token
                # Maya cancels. Keep Leo's ID and pending input in both trials.
                # In the faulty trial only, intentionally select the wrong KV row.
                batch.owners = [1]
                batch.inputs = picks[1:, None]
                for layer in batch.cache:
                    layer.filter([source])
                print(f"Leo moves to row 1 with {name}'s cache, still {cached} positions.")
            else:
                batch.inputs = picks[:, None]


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
    modes.add_argument("--chunked", action="store_true", help="give Leo turns during Cleo's prefill")
    modes.add_argument("--walkthrough", action="store_true", help="trace KV timing and a wrong-row example")
    args = parser.parse_args()
    if LIMIT < 1:
        raise ValueError("Choose a positive output limit.")
    model, tokenizer = load(MODEL)
    if args.walkthrough:
        walkthrough(model, tokenizer)
        return
    if args.chunked:
        print(MODEL, mx.default_device())
        compare_chunks(model, tokenizer)
        return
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
