# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02j_chunked_prefill.py to time a long prompt during a reply."""
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: double the catalog or try a smaller chunk.
ROWS = 128
CHUNKS = (256, 128)
TRIALS = 5
ARRIVE_AFTER = 8


def make_prompts(tokenizer):
    def encode(catalog, question):
        messages = [{"role": "system", "content": "Shop catalog: " + catalog},
                    {"role": "user", "content": question}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(text, add_special_tokens=False)

    short = "CAP-714 is red. CAP-741 is green."
    extra = "".join(f"HAT-{100+i} is white.\n" for i in range(ROWS))
    return {
        "A": encode(short, "What color is CAP-714? Reply with one lowercase word."),
        "B": encode(short, "Repeat this packing note exactly, without quotes: "
                    "'Fold the scarf in half, wrap it in tissue paper, and put it in the box "
                    "with the green cap.'"),
        "C": encode(extra + short, "What color is CAP-741? Answer in the format "
                    "'It is [color].' Omit quotes."),
    }


def run(model, prompts, stop, size):
    engine = BatchGenerator(model, completion_batch_size=2, prefill_batch_size=2,
                            prefill_step_size=size, stop_tokens=[[stop]], max_tokens=64)
    tokens = {name: [] for name in prompts}
    times = {name: [] for name in prompts}
    finished = {}
    progress = []
    arrival = None
    try:
        mx.synchronize(engine.stream)
        start = perf_counter()
        owners = dict(zip(engine.insert([prompts["A"], prompts["B"]]), "AB", strict=True))
        while len(finished) < 3:
            reads, replies = engine.next()
            now = (perf_counter() - start) * 1000
            if not reads and not replies:
                raise RuntimeError("No active requests. Check C's arrival.")
            for step in reads:
                if owners[step.uid] == "C":
                    progress.append(step.progress[0])
            for item in replies:
                name = owners[item.uid]
                if item.finish_reason == "stop":
                    finished[name] = now
                elif item.finish_reason:
                    raise RuntimeError(f"{name} hit the output limit.")
                else:
                    tokens[name].append(item.token)
                    times[name].append(now)
            if arrival is None and len(times["B"]) == ARRIVE_AFTER:
                assert "A" in finished, "C needs A's free slot."
                arrival = now
                uid, = engine.insert([prompts["C"]])
                owners[uid] = "C"
    finally:
        engine.close()

    # MLX feeds the last prompt token separately to start generation.
    n = len(prompts["C"])
    assert progress == [*range(size, n - 1, size), n - 1, n], progress
    b = [t - arrival for t in times["B"][ARRIVE_AFTER - 1:]]
    longest = max(end - begin for begin, end in zip(b, b[1:]))
    first = times["C"][0] - arrival
    rate = 1000 * sum(map(len, tokens.values())) / max(finished.values())
    return tokens, progress, (longest, first, rate), b


def main():
    model, tokenizer = load(MODEL)
    prompts = make_prompts(tokenizer)
    n = len(prompts["C"])
    sizes = (n, *CHUNKS)
    assert TRIALS > 0 and all(max(len(prompts[k]) for k in "AB") <= s < n for s in CHUNKS)
    print(MODEL, mx.default_device(), "C arrives at B's token", ARRIVE_AFTER)
    runs = {s: [] for s in sizes}
    reference = None
    for trial in range(TRIALS + 1):
        i = trial % len(sizes)
        for size in sizes[i:] + sizes[:i]:
            result = run(model, prompts, tokenizer.eos_token_id, size)
            if reference is None:
                reference = result[0]
                for name, ids in reference.items():
                    print(name, len(ids), "tokens:", tokenizer.decode(ids))
            assert result[0] == reference, "Reply token IDs changed across runs."
            if trial:  # Drop one warm-up per size.
                runs[size].append(result)

    print(f"Identical replies. Medians of {TRIALS} trials per schedule.")
    for size, samples in runs.items():
        label = "One pass" if size == n else f"Up to {size} tokens per chunk"
        gap, first, rate = map(median, zip(*(r[2] for r in samples)))
        _, progress, (_, example_first, _), b = sorted(samples, key=lambda r: r[2][0])[len(samples)//2]
        print(f"\n{label}. C's cumulative prompt tokens: {progress}")
        print(f"B's longest gap {gap:.1f} ms | C's first token {first:.1f} ms | "
              f"all replies {rate:.1f} tokens/s")
        print("One run in ms from C's arrival. B:", [round(t, 1) for t in b],
              "C starts:", round(example_first, 1))


if __name__ == "__main__":
    main()
