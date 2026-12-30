# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02p_gpu_timer.py to time one job at two stopping points."""
import argparse
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm import load

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: try --stale to return the previous output on trial two.
ROWS, LAYERS, TRIALS = 128, 8, 9


def projections(model):
    """Same feed-forward expansion weights as the earlier roofline experiment."""
    weights = []
    for layer in model.model.layers[:LAYERS]:
        p = layer.mlp.up_proj
        w = mx.dequantize(p.weight, p.scales, p.biases, group_size=p.group_size, bits=p.bits)
        weights.append(w.astype(mx.float16))
    mx.eval(weights)
    return weights


def measure(inputs, weights, replay=None):
    # Exclude generating inputs and any earlier work from both timers.
    mx.eval(inputs)
    mx.synchronize()
    start = perf_counter_ns()
    outputs = replay if replay is not None else [
        x @ w.T for x, w in zip(inputs, weights, strict=True)
    ]
    mx.async_eval(outputs)
    submitted = perf_counter_ns()
    mx.eval(outputs)
    mx.synchronize()
    ready = perf_counter_ns()
    return outputs, (submitted - start) / 1e6, (ready - start) / 1e6


def correct(inputs, weights, outputs):
    # Check the actual timed outputs after the clock stops, using higher precision.
    for x, w, y in zip(inputs, weights, outputs, strict=True):
        reference = x.astype(mx.float32) @ w.astype(mx.float32).T
        if not mx.allclose(y.astype(mx.float32), reference, atol=0.01, rtol=0.01).item():
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--stale", action="store_true", help="Deliberately reuse trial one's answer")
    args = parser.parse_args()
    if args.rows < 1 or TRIALS < 2:
        parser.error("Use positive rows and at least two trials.")
    mx.set_default_device(mx.gpu)
    mx.random.seed(42)
    model, _ = load(MODEL)
    weights = projections(model)
    print(f"{len(weights)} independent FP16 projections, rows={args.rows}, {mx.default_device()}")
    print("Trial     Submitted       Ready      Output check")
    early, complete, previous = [], [], None
    for trial in range(TRIALS + 1):
        inputs = [mx.random.normal((args.rows, w.shape[1]), dtype=mx.float16) for w in weights]
        faulty = args.stale and trial == 2
        outputs, sent, ready = measure(inputs, weights, previous if faulty else None)
        ok = correct(inputs, weights, outputs)
        if not trial:
            if not ok:
                raise RuntimeError("Warm-up failed the output check")
            continue
        print(f"{trial:>3}     {sent:>7.3f} ms   {ready:>7.3f} ms      {'pass' if ok else 'FAIL'}")
        if faulty and not ok:
            print("Caught trial one's stale result on fresh input. Rejecting the benchmark.")
            return
        if faulty or not ok:
            raise RuntimeError(f"Unexpected check result on trial {trial}")
        early.append(sent)
        complete.append(ready)
        previous = outputs
    print(f"Median  {median(early):>7.3f} ms   {median(complete):>7.3f} ms")
    print(f"Ratio of medians: {median(complete) / median(early):.1f}x. Same jobs, two stop times.")


if __name__ == "__main__":
    main()
