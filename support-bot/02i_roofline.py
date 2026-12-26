# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Measure weight reuse on Apple silicon. Run uv run support-bot/02i_roofline.py."""
from random import Random
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: add a row count, or try fewer distinct matrices.
ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
LAYERS = 8
TRIALS = 7


def projections(model):
    # Unpack once so each timed operation uses ordinary 16-bit matrix math.
    weights = []
    for layer in model.model.layers[:LAYERS]:
        p = layer.mlp.up_proj
        w = mx.dequantize(p.weight, p.scales, p.biases, group_size=p.group_size,
                          bits=p.bits).astype(mx.float16)
        weights.append(w)
    mx.eval(*weights)
    return weights


def work(rows, weights):
    # Ideal traffic: each weight read once, one input read and output written
    # per projection. Actual traffic depends on tiling and hardware caches.
    out_dim, in_dim = weights[0].shape
    ops = 2 * rows * in_dim * out_dim * len(weights)
    traffic = sum(w.nbytes for w in weights) + 2 * rows * (in_dim + out_dim) * len(weights)
    return ops, traffic


def measure(rows, weights):
    # Independent synthetic hidden states for each projection. No tokenization,
    # attention, sampling or generation in the measured interval.
    x = mx.random.normal((len(weights), rows, weights[0].shape[1]), dtype=mx.float16)
    inputs = [x[i] for i in range(len(weights))]
    mx.eval(*inputs)
    mx.synchronize()
    start = perf_counter()
    outputs = [v @ w.T for v, w in zip(inputs, weights, strict=True)]
    mx.eval(*outputs)
    mx.synchronize()
    elapsed = perf_counter() - start

    # Check a few features for every layer against float32 dot products.
    errors = []
    for v, w, y in zip(inputs, weights, outputs, strict=True):
        sample = v[::max(rows-1, 1)].astype(mx.float32)
        reference = mx.sum(sample[:, None, :] * w[None, :8, :].astype(mx.float32), axis=-1)
        actual = y[::max(rows-1, 1), :8].astype(mx.float32)
        errors.append(mx.max(mx.abs(actual - reference) / (1 + mx.abs(reference))))
    error = mx.max(mx.stack(errors)).item()
    if not error < 0.01:
        raise ValueError(f"Sample check failed for {rows} rows: {error:.6f}")
    return elapsed


def main():
    if 1 not in ROWS or min(ROWS) < 1 or TRIALS < 1 or len(set(ROWS)) != len(ROWS):
        raise ValueError("Use distinct positive row counts including 1, and positive trials.")
    model, _ = load(MODEL)
    if not 1 <= LAYERS <= len(model.model.layers):
        raise ValueError("Choose between 1 and the model's layer count.")
    weights = projections(model)
    out_dim, in_dim = weights[0].shape
    print(mx.default_device(), f"{LAYERS} independent FP16 projections, {in_dim} -> {out_dim}")
    print(f"{sum(w.nbytes for w in weights)/1e9:.3f} GB of weights per sweep.")
    print("Predict: how much longer will eight rows take than one?")
    mx.random.seed(42)
    rng = Random(42)
    runs = {rows: [] for rows in ROWS}
    for rows in ROWS:
        measure(rows, weights)
    order = list(ROWS)
    for _ in range(TRIALS):
        rng.shuffle(order)
        for rows in order:
            runs[rows].append(measure(rows, weights))

    base = median(runs[1])
    print(f"Median of {TRIALS} timed sweeps after warm-up. Estimated ops/byte.")
    print(" Rows    Total ms   Time vs 1   ms per row   Ops/byte   TFLOP/s")
    for rows in sorted(ROWS):
        seconds = median(runs[rows])
        ops, traffic = work(rows, weights)
        ms = seconds * 1000
        print(f"{rows:5} {ms:11.3f} {seconds/base:10.2f}x {ms/rows:12.4f}"
              f" {ops/traffic:10.1f} {ops/seconds/1e12:9.2f}")
    print("Times include dispatch and synchronization. No hardware traffic counters.")


if __name__ == "__main__":
    main()
