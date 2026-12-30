# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Greedy prompt lookup on Apple silicon. Only --compare loads a second model."""
import argparse
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

# KNOBS TO BREAK IT: try --borrow 1 or --borrow 16 with --trace.
BORROW, LIMIT = 8, 128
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


def build_index(prompt, special, borrow):
    # Keep the last usable occurrence. Never cross a chat boundary.
    index, end = {}, len(prompt)
    for i in reversed(range(len(prompt))):
        if prompt[i] in special:
            end = i
            continue
        for n in (2, 3, 4):
            if i + n < end:
                key = tuple(prompt[i:i+n])
                index.setdefault(key, prompt[i+n:min(end, i+n+borrow)])
    return index


def lookup(index, output):
    for n in (4, 3, 2):
        if len(output) >= n:
            key = tuple(output[-n:])
            if key in index:
                return key, index[key]
    return (), []


def generate(target, small, tok, ids, mode, borrow):
    cache = make_prompt_cache(target)
    index = build_index(ids, set(tok.all_special_ids), borrow) if mode == "Lookup" else {}
    helper = make_prompt_cache(small) if mode == "Adaptive" else None
    pending = small_input = mx.array(ids)
    output, trace, size = [], [], 4
    while len(output) < LIMIT:
        left = LIMIT - len(output)
        key, draft = lookup(index, output) if index else ((), [])
        guesses = [mx.array(draft[:left])] if draft else []
        if helper:
            for _ in range(min(size, left)):
                scores = small(small_input[None], cache=helper)[0, -1]
                small_input = mx.argmax(scores, keepdims=True)
                mx.async_eval(small_input)
                guesses.append(small_input)
        block = mx.concatenate([pending, *guesses]) if guesses else pending
        n = block.size - pending.size
        logits = target(block[None], cache=cache)[0, -(n + 1):]
        picks = mx.argmax(logits, axis=-1).tolist()
        offered = block[-n:].tolist() if n else []
        kept = 0
        for i, pick in enumerate(picks):
            match = i < n and pick == offered[i]
            kept += int(match)
            output.append(pick)
            if pick in tok.eos_token_ids or len(output) == LIMIT or not match:
                break
        trace.append((key, offered, kept, len(output)))
        if output[-1] in tok.eos_token_ids or len(output) == LIMIT:
            return output, trace
        pending = mx.array([output[-1]])
        if n > kept:
            trim_prompt_cache(cache, n - kept)
        if helper:
            trim_prompt_cache(helper, max(0, n - kept - 1))
            small_input = mx.array([offered[-1], output[-1]]) if n == kept else pending
            size = min(8, size * 2) if n == kept else max(1, size // 2)


def benchmark(target, small, tok, task, args):
    messages = [{"role": "system", "content": "Shop policy: " + POLICY},
                {"role": "user", "content": task}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    modes = ["7B alone", "Lookup"] + (["Adaptive"] if small is not None else [])
    times, traces, reference = {m: [] for m in modes}, {}, None
    for trial in range(args.repeats + 1):  # Warm up, then rotate the running order.
        shift = trial % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            mx.synchronize()
            start = perf_counter()
            reply, trace = generate(target, small, tok, ids, mode, args.borrow)
            mx.synchronize()
            elapsed = 1000 * (perf_counter() - start)
            if reference is None:
                reference = reply
            if reply != reference or reply[-1] not in tok.eos_token_ids:
                raise RuntimeError(f"{mode}: greedy IDs changed or reply hit limit")
            if trial:
                times[mode].append(elapsed)
                traces.setdefault(mode, trace)
    print(tok.decode(reference[:-1]))
    print(f"All {len(reference)} token IDs matched including stop.")
    for mode, rows in traces.items():
        kept, offered = sum(r[2] for r in rows), sum(len(r[1]) for r in rows)
        ratio = f"{kept}/{offered} kept" if offered else "no drafts"
        print(f"{mode:9} {median(times[mode]):6.1f} ms   {len(rows):2} calls   {ratio}")
    rows = traces["Lookup"]
    print("Lookup calls with no draft:", sum(not r[1] for r in rows))
    if args.trace:
        for i, (key, draft, kept, end) in enumerate(rows, 1):
            if draft:
                print(f"Call {i} after {tok.decode(list(key))!r}: {tok.decode(draft)!r} "
                      f"kept {kept}/{len(draft)}, through position {end}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Also run the adaptive drafter")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--borrow", type=int, default=BORROW, choices=range(1, 17))
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one timed run.")
    target, tok = load(TARGET)
    small = None
    if args.compare:
        small, other = load(DRAFTER)
        if tok.get_vocab() != other.get_vocab():
            raise ValueError("Token IDs must agree.")
    print(f"{mx.default_device()} | Median of {args.repeats} runs. Counts from first timed run.")
    for name, task in TASKS.items():
        if args.task is None or name == args.task:
            print(f"\n{name}")
            benchmark(target, small, tok, task, args)


if __name__ == "__main__":
    main()
