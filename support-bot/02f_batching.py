# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run on Apple silicon with uv run support-bot/02f_batching.py."""
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: swap the second request or try a bigger batch.
REQUESTS = (("CAP-714", "red"), ("CAP-741", "green"))
REPEATS = 5


def prepare(tokenizer, requests):
    rows = []
    for code, color in requests:
        messages = [
            {"role": "system", "content": f"Use the shop catalog entry. {code} is {color}."},
            {"role": "user", "content": f"What color is {code}? Reply in this exact format: "
             f"'The color of {code} is [color].' Omit the quotes."},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rows.append(tokenizer.encode(text, add_special_tokens=False))
    if len({len(row) for row in rows}) != 1:
        raise ValueError("This example needs prompts of equal token length.")
    one_by_one = [mx.array([row]) for row in rows]
    together = [mx.array(rows)]
    mx.eval(*one_by_one, *together)
    return one_by_one, together


def run(model, groups, stop):
    # All requests arrive at time zero. Group size is the only scheduling change.
    results = []
    mx.synchronize()
    start = perf_counter()
    for prompts in groups:
        cache = make_prompt_cache(model)
        x = prompts
        replies = [[] for _ in range(len(prompts))]
        arrivals = []
        for _ in range(32):
            scores = model(x, cache=cache)[:, -1, :]
            picks = mx.argmax(scores, axis=-1)
            ids = picks.tolist()  # Wait for every row's token on the GPU.
            now = (perf_counter() - start) * 1000
            if stop in ids:
                if not all(i == stop for i in ids):
                    raise ValueError("Use equal-length replies for this fixed batch example.")
                break
            arrivals.append(now)
            for reply, token in zip(replies, ids, strict=True):
                reply.append(token)
            x = picks[:, None]  # Each row gets its own last pick as its next input.
        else:
            raise RuntimeError("No stop token within 32 steps.")
        results.extend((reply, arrivals, now) for reply in replies)
    return results


def report(tokenizer, name, trials):
    # Pick one real run by median time to the final stop, preserving the timeline.
    ordered = sorted(trials, key=lambda rows: rows[-1][2])
    rows = ordered[len(ordered) // 2]
    total = rows[-1][2]
    count = sum(len(reply) for reply, _, _ in rows)
    print(f"\n{name}: {count} visible tokens in {total:.1f} ms, {1000*count/total:.1f} tokens/s")
    for n, (reply, arrivals, end) in enumerate(rows, 1):
        gap = median(b-a for a, b in zip(arrivals, arrivals[1:]))
        print(f"Customer {n}: {tokenizer.decode(reply)}")
        print(f"  First {arrivals[0]:.1f} ms, typical gap {gap:.1f} ms, stop {end:.1f} ms")
        print("  Token times (ms):", [round(t, 1) for t in arrivals])
    return total


def main():
    if REPEATS < 1 or REPEATS % 2 == 0:
        raise ValueError("Use a positive odd trial count for a single median run.")
    model, tokenizer = load(MODEL)
    modes = prepare(tokenizer, REQUESTS)
    print(MODEL, mx.default_device(), "Batch shape", modes[1][0].shape)
    print(f"One warm-up per mode, then {REPEATS} trials each. Times include queueing.")
    stop = tokenizer.eos_token_id
    expected = [f"The color of {code} is {color}." for code, color in REQUESTS]
    trials = [[], []]
    reference = None
    for trial in range(REPEATS + 1):
        for i in ((0, 1) if trial % 2 == 0 else (1, 0)):
            rows = run(model, modes[i], stop)
            answers = [reply for reply, _, _ in rows]
            assert [tokenizer.decode(reply) for reply in answers] == expected
            if reference is None:
                reference = answers
            assert answers == reference, "Generated token IDs changed."
            if trial:
                trials[i].append(rows)
    print("First reply in pieces:", [tokenizer.decode([t]) for t in reference[0]])
    serial = report(tokenizer, "One at a time", trials[0])
    batch = report(tokenizer, "Together", trials[1])
    print(f"Combined throughput ratio: {serial / batch:.2f}x")


if __name__ == "__main__":
    main()
