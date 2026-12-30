# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Compare fixed and adaptive greedy drafting on Apple silicon. Try --trace."""
import argparse
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

# KNOBS TO BREAK IT: try --start 1 or --start 8, or change the policy.
START, CAP, LIMIT = 4, 8, 128
TARGET = "mlx-community/Qwen2.5-7B-Instruct-4bit"
DRAFTER = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
POLICY = ("You can exchange an unworn cap within 30 days of delivery. "
          "Keep the original tag attached and include the packing slip. "
          "We ship the replacement after we receive the original cap.")
TASKS = {
    "Copy": "Repeat the policy word for word. Output only the policy.",
    "Rewrite": "A customer bought the wrong size. Write a warm reply in your own words "
               "using the policy. Use two short sentences and no greeting.",
    "Mixed": "First copy the entire policy word for word. Then on a new line write a "
             "warm two-sentence reply in your own words to a customer who bought the "
             "wrong size. No headings.",
}
MODES = {"7B alone": 0, "Fixed 1": 1, "Fixed 4": 4, "Fixed 8": 8, "Adaptive": None}


def next_size(size, kept):
    return min(CAP, size * 2) if kept == size else max(1, size // 2)


def generate(target, small, prompt, stops, fixed, start):
    """Every mode uses the same target path. Zero guesses means plain greedy."""
    big_cache = make_prompt_cache(target)
    small_cache = make_prompt_cache(small) if fixed != 0 else None
    pending = small_input = prompt
    output, rounds = [], []
    size = start if fixed is None else fixed
    while len(output) < LIMIT:
        count = min(size, LIMIT - len(output))
        guesses = []
        for _ in range(count):
            logits = small(small_input[None], cache=small_cache)[0, -1]
            small_input = mx.argmax(logits, keepdims=True)
            mx.async_eval(small_input)
            guesses.append(small_input)

        # The final pending token predicts guess 1. Also get a possible bonus.
        block = mx.concatenate([pending, *guesses]) if count else pending
        scores = target(block[None], cache=big_cache)[0, -(count + 1):]
        picks = mx.argmax(scores, axis=-1).tolist()
        draft = block[-count:].tolist() if count else []
        kept, before = 0, len(output)
        for i, pick in enumerate(picks):
            output.append(pick)
            matched = i < count and pick == draft[i]
            kept += int(matched)
            if pick in stops or len(output) == LIMIT or not matched:
                break
        rounds.append((count, kept, output[before:]))
        if output[-1] in stops or len(output) == LIMIT:
            return output, rounds

        pending = mx.array([output[-1]])
        if count:
            # Rewind the rejected suffix. The drafter never processed its last guess.
            trim_prompt_cache(big_cache, count - kept)
            trim_prompt_cache(small_cache, max(0, count - kept - 1))
            small_input = mx.array([draft[-1], output[-1]]) if kept == count else pending
            if fixed is None:
                size = next_size(size, kept)


def benchmark(target, small, tok, task, args):
    messages = [{"role": "system", "content": "Shop policy: " + POLICY},
                {"role": "user", "content": task}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt = mx.array(tok.encode(text, add_special_tokens=False))
    mx.eval(prompt)
    names, reference = list(MODES), None
    times, traces = {name: [] for name in names}, {}
    # One warmup per mode, then rotate the order so each mode runs first once.
    for trial in range(args.repeats + 1):
        shift = trial % len(names)
        for name in names[shift:] + names[:shift]:
            mx.synchronize()
            t = perf_counter()
            ids, trace = generate(target, small, prompt, tok.eos_token_ids, MODES[name], args.start)
            mx.synchronize()
            elapsed = (perf_counter() - t) * 1000
            if reference is None:
                reference = ids
            if ids != reference or ids[-1] not in tok.eos_token_ids:
                raise RuntimeError(f"{name}: changed greedy tokens or incomplete reply")
            if trial:
                times[name].append(elapsed)
                traces.setdefault(name, trace)

    print(tok.decode(reference[:-1]))
    print(f"All modes matched all {len(reference)} token IDs including stop.")
    print("Mode       Median ms    Rounds    Kept/proposed")
    for name, runs in times.items():
        trace = traces[name]
        offered, kept = sum(r[0] for r in trace), sum(r[1] for r in trace)
        ratio = f"{kept}/{offered}" if offered else "-"
        print(f"{name:10} {median(runs):9.1f} {len(trace):9}    {ratio}")
    print("Adaptive draft sizes:", *(n for n, _, _ in traces["Adaptive"]))
    if args.trace:
        print("Adaptive round   Kept/drafted   New output")
        for i, (n, kept, piece) in enumerate(traces["Adaptive"], 1):
            print(f"{i:14}   {kept}/{n}            {tok.decode(piece)!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--start", type=int, choices=(1, 2, 4, 8), default=START)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one measured run.")
    target, tok = load(TARGET)
    small, small_tok = load(DRAFTER)
    if small_tok.get_vocab() != tok.get_vocab():
        raise ValueError("Token IDs must agree.")
    print(f"{mx.default_device()} | {args.repeats} timed runs per mode, fresh caches.")
    print("Times include prompt processing and generation. Counts use the first timed run.")
    for name, task in TASKS.items():
        if args.task is None or name == args.task:
            print(f"\n{name}")
            benchmark(target, small, tok, task, args)


if __name__ == "__main__":
    main()
