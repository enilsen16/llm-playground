# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Measure first-token work on one Mac, then simulate choosing between two replicas."""
import argparse
from math import isfinite
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: --wait 0 or --wait 1500 changes only A's simulated queue.
WAIT_MS, BLOCK, TRIALS = 150, 16, 5
CATALOG_ROWS = (8, 330)
QUESTIONS = [("CAP-714", "red"), ("CAP-741", "green")]


def encode(tok, rows, code=None):
    hats = [f"HAT-{100+i} is white." for i in range(rows)]
    catalog = "\n".join(hats + ["CAP-741 is green.", "CAP-714 is red."])
    system = "Use this catalog. Reply with just the lowercase color.\n" + catalog
    messages = [dict(role="system", content=system)]
    if code:
        messages.append(dict(role="user", content=f"What color is {code}?"))
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=bool(code))
    return tok.encode(text, add_special_tokens=False)


def common_blocks(prefix, request):
    # Keep at least one input for the call that produces first-token scores.
    limit = min(len(prefix), len(request) - 1)
    match = next((i for i in range(limit) if prefix[i] != request[i]), limit)
    return match // BLOCK * BLOCK


def first(model, ids, prefix, saved):
    mx.synchronize()
    start = perf_counter()
    used = common_blocks(prefix, ids)
    cache = make_prompt_cache(model)
    if used:
        for dest, src in zip(cache, saved, strict=True):
            k, v, _ = src.state
            dest.state = k[:, :, :used], v[:, :, :used], used
    hidden = model.model(mx.array([ids[used:]]), cache=cache)
    token = mx.argmax(model.lm_head(hidden[:, -1:, :])[0, 0]).item()
    mx.synchronize()
    elapsed = (perf_counter() - start) * 1000
    assert all(c.offset == len(ids) for c in cache)
    return elapsed, token, used


def measure(model, tok, rows):
    prefix = encode(tok, rows)
    saved = make_prompt_cache(model)
    model.model(mx.array([prefix]), cache=saved)
    mx.eval([c.state[:2] for c in saved])
    timings = {"A": [], "B": []}
    lengths = set()
    for trial in range(TRIALS + 1):
        code, expected = QUESTIONS[trial % len(QUESTIONS)]
        ids = encode(tok, rows, code)
        picks = {}
        for server in ("AB" if trial % 2 == 0 else "BA"):
            ms, token, used = first(model, ids, prefix if server == "A" else [], saved)
            if server == "A":
                lengths.add((len(ids), used))
            if trial:  # Exclude one warm-up for each path.
                timings[server].append(ms)
            picks[server] = token
        if picks["A"] != picks["B"] or tok.decode([picks["A"]]).strip() != expected:
            raise RuntimeError(f"Check failed for {code}: {picks}")
        assert all(c.offset == len(prefix) for c in saved)
    assert len(lengths) == 1
    total, shared = lengths.pop()
    print(f"\n{total} prompt tokens. A reuses {shared}, reads {total-shared}. B reads {total}.")
    for server, times in timings.items():
        print(f"{server} measured ms:", [round(t, 2) for t in times])
    return median(timings["A"]), median(timings["B"])


def route(cached, fresh, wait):
    # Equal network costs. B is idle. Compare predicted time to first token.
    a, b = wait + cached, fresh
    if abs(a - b) < 1e-9:
        return "tie"
    return "A" if a < b else "B"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=float, default=WAIT_MS, help="A's queue in ms")
    wait = parser.parse_args().wait
    if not isfinite(wait) or wait < 0:
        parser.error("Use a finite nonnegative wait in milliseconds.")
    mx.set_default_device(mx.gpu)
    model, tok = load(MODEL)
    print("Measured on one GPU. Simulated queues and two identical model replicas.")
    print("A has the catalog. B starts immediately with an empty KV cache.")
    for rows in CATALOG_ROWS:
        cached, fresh = measure(model, tok, rows)
        print(f"Median processing: A {cached:.2f} ms, B {fresh:.2f} ms")
        if fresh > cached:
            print(f"A wins with a wait below {fresh - cached:.2f} ms.")
        else:
            print("A has no measured processing advantage.")
        for delay in sorted({0, wait, 1500}):
            print(f"Wait {delay:g} ms -> A {delay+cached:.2f} ms, B {fresh:.2f} ms"
                  f" -> {route(cached, fresh, delay)}")
    print("All first tokens matched the catalog and agreed across both paths.")


if __name__ == "__main__":
    main()
