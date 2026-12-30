# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Time two greedy generation paths on Apple silicon with the same prompts."""
import argparse
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, speculative_generate_step

# KNOBS TO BREAK IT: change --draft to 1 or 8. Try rewriting the policy.
DRAFT_SIZE, REPEATS, LIMIT = 4, 5, 80
TARGET = "mlx-community/Qwen2.5-7B-Instruct-4bit"
DRAFTER = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
POLICY = ("You can exchange an unworn cap within 30 days of delivery. "
          "Keep the original tag attached and include the packing slip. "
          "We ship the replacement after we receive the original cap.")
TASKS = {
    "Copy": "Repeat the policy word for word. Output only the policy.",
    "Rewrite": "A customer bought the wrong size. Write a warm reply in your own words "
               "using the policy. Use two short sentences and no greeting.",
}


@dataclass
class Run:
    tokens: list[int]
    ms: float
    accepted: int
    proposed: int
    rounds: list[int]


def run(target, drafter, prompt, stops, size):
    # Both paths start with fresh caches and the same tokenized prompt.
    tokens, rounds = [], []
    new_round = True
    proposed = 0
    mx.synchronize(generation_stream)
    start = perf_counter()
    if drafter is None:
        steps = generate_step(prompt, target, max_tokens=LIMIT)
    else:
        steps = speculative_generate_step(prompt, target, drafter,
                                          num_draft_tokens=size, max_tokens=LIMIT)
    try:
        for step in steps:
            token = step[0]
            if drafter is not None:
                # MLX emits accepted guesses, then one correction or bonus per round.
                if new_round:
                    proposed += min(size, LIMIT - len(tokens))
                    rounds.append(0)
                from_draft = step[2]
                rounds[-1] += int(from_draft)
                new_round = not from_draft
            tokens.append(token)
            if token in stops:
                break
    finally:
        steps.close()
        mx.synchronize(generation_stream)
    elapsed = 1000 * (perf_counter() - start)
    return Run(tokens, elapsed, sum(rounds), proposed, rounds)


def benchmark(target, drafter, tok, task, size, repeats):
    messages = [{"role": "system", "content": "Shop policy: " + POLICY},
                {"role": "user", "content": task}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt = mx.array(tok.encode(text, add_special_tokens=False))
    mx.eval(prompt)
    solo, pair = [], []
    reference = None
    # Warm both paths once, then alternate which goes first.
    for trial in range(repeats + 1):
        paths = [(None, solo), (drafter, pair)]
        for helper, results in (paths[::-1] if trial % 2 else paths):
            result = run(target, helper, prompt, tok.eos_token_ids, size)
            if reference is None:
                reference = result.tokens
            if result.tokens != reference:
                raise RuntimeError("Greedy token IDs differed. No timing comparison.")
            if trial:
                results.append(result)

    stopped = reference[-1] in tok.eos_token_ids
    print(tok.decode(reference[:-1] if stopped else reference))
    print(f"Identical {len(reference)} token IDs " +
          ("including stop." if stopped else "through the output limit."))
    baseline = median(r.ms for r in solo)
    assisted = median(r.ms for r in pair)
    sample = pair[0]
    print("Accepted guesses per round:", *sample.rounds)
    print(f"First measured reply: {sample.accepted}/{sample.proposed} guesses kept "
          f"({sample.accepted / sample.proposed:.1%}), {len(sample.rounds)} rounds.")
    print(f"7B alone: {baseline:.1f} ms. With 0.5B: {assisted:.1f} ms.")
    print(f"Speed ratio (alone time / paired time): {baseline / assisted:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=int, choices=range(1, 9), default=DRAFT_SIZE)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one timed repeat.")
    target, tok = load(TARGET)
    drafter, small_tok = load(DRAFTER)
    if tok.get_vocab() != small_tok.get_vocab():
        raise ValueError("The models must agree on token IDs.")
    print(f"{mx.default_device()} | Up to {args.draft} guesses per round.")
    print(f"Median of {args.repeats} runs including prompt processing and generation.")
    print("Counts include stop tokens and guesses discarded at the end.")
    for name, task in TASKS.items():
        print(f"\n{name}")
        benchmark(target, drafter, tok, task, args.draft, args.repeats)


if __name__ == "__main__":
    main()
