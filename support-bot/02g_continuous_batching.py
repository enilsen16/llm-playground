# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Two slots and three customers. Run uv run support-bot/02g_continuous_batching.py."""
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: try 1 (while both slots are busy) or 20 (late arrival).
ARRIVE_AFTER = 8  # C arrives when B receives this many visible tokens.
TRIALS = 5
QUESTIONS = {
    "A": "What color is CAP-714? Reply with one lowercase word.",
    "B": "Repeat this packing note exactly, without quotes: "
         "'Fold the scarf in half, wrap it in tissue paper, and put it in the box "
         "with the green cap.'",
    "C": "What color is CAP-741? Answer in the format 'It is [color].' Omit quotes.",
}


def encode(tokenizer, question):
    messages = [
        {"role": "system", "content": "Shop catalog: CAP-714 is red. CAP-741 is green."},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def run(model, prompts, stop, continuous):
    engine = BatchGenerator(model, completion_batch_size=2, prefill_batch_size=2,
                            stop_tokens=[[stop]], max_tokens=64)
    tokens = {name: [] for name in prompts}
    times = {name: [] for name in prompts}
    finished = {}
    arrived = admitted = None
    try:
        mx.synchronize(engine.stream)
        start = perf_counter()
        owners = dict(zip(engine.insert([prompts["A"], prompts["B"]]), "AB", strict=True))
        while len(finished) < 3:
            responses = engine.next_generated()
            now = (perf_counter() - start) * 1000
            if not responses:
                raise RuntimeError("No active requests. Check the arrival setting.")
            for item in responses:
                name = owners[item.uid]
                if item.finish_reason == "stop":
                    finished[name] = now
                elif item.finish_reason:
                    raise RuntimeError(f"{name} hit the output limit.")
                else:
                    tokens[name].append(item.token)
                    times[name].append(now)

            if arrived is None and len(tokens["B"]) == ARRIVE_AFTER:
                arrived = now
            if arrived is None and "B" in finished:
                raise ValueError("Choose an arrival within B's visible reply.")
            # Same engine in both runs. Only the rule for admitting C changes.
            if arrived is not None and admitted is None:
                if len(finished) >= (1 if continuous else 2):
                    admitted = now
                    uid, = engine.insert([prompts["C"]])
                    owners[uid] = "C"
    finally:
        engine.close()
    return tokens, times, finished, arrived, admitted


def wait_for_c(result):
    _, times, _, arrived, _ = result
    return times["C"][0] - arrived


def report(label, runs):
    print(f"\n{label}, medians over {len(runs)} runs")
    print(f"C arrival to first token: {median(map(wait_for_c, runs)):.1f} ms")
    print(f"B start to stop: {median(r[2]['B'] for r in runs):.1f} ms")
    print(f"All done: {median(max(r[2].values()) for r in runs):.1f} ms")
    # Show one complete timeline rather than blending timestamps across runs.
    _, times, ends, arrived, admitted = sorted(runs, key=wait_for_c)[len(runs)//2]
    print(f"Run with middle C wait. C arrived {arrived:.1f}, admitted {admitted:.1f} ms")
    for name in "ABC":
        print(f"  {name} tokens (ms):", [round(t, 1) for t in times[name]],
              f"stop {ends[name]:.1f}")


def main():
    if ARRIVE_AFTER < 1 or TRIALS < 1 or TRIALS % 2 == 0:
        raise ValueError("Use a positive arrival and a positive odd trial count.")
    model, tokenizer = load(MODEL)
    prompts = {name: encode(tokenizer, q) for name, q in QUESTIONS.items()}
    print(MODEL, mx.default_device(), f"C arrives after token {ARRIVE_AFTER} of B.")
    trials = {False: [], True: []}
    reference = None
    for trial in range(TRIALS + 1):
        for continuous in ((False, True) if trial % 2 == 0 else (True, False)):
            result = run(model, prompts, tokenizer.eos_token_id, continuous)
            tokens, _, ends, arrived, admitted = result
            if reference is None:
                reference = tokens
                for name, ids in tokens.items():
                    print(name, len(ids), "tokens:", tokenizer.decode(ids))
            assert tokens == reference, "Token IDs changed across runs."
            boundary = (min if continuous else max)(ends["A"], ends["B"])
            assert admitted == max(arrived, boundary)
            if trial:  # First pair warms up the GPU.
                trials[continuous].append(result)
    report("Static admission", trials[False])
    report("Continuous admission", trials[True])


if __name__ == "__main__":
    main()
