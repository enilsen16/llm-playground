# Sparse attention experiments

These are small experiments to learn how sparse attention makes long context cheaper. Each token reads only a few picked blocks of earlier text, not every earlier token. Everything here runs on one Apple-silicon laptop. No CUDA is necessary.

## Contents

| Path | What it is |
|---|---|
| [`nanogpt-moba/`](nanogpt-moba/) | A fork of [nanoGPT](https://github.com/karpathy/nanoGPT) with MoBA sparse attention, rotary positions, PG-19 book data, benchmarks and tests. See [`nanogpt-moba/MOBA.md`](nanogpt-moba/MOBA.md). |
| [`demos/moba_demo.py`](demos/moba_demo.py) | A demo in one file (about 4 minutes): a tiny model solves a recall puzzle with MoBA. The demo prints which blocks the model picked. |
| [`notes/subquadratic.md`](notes/subquadratic.md) | Notes on Subquadratic's SubQ Savant model: how its sparse attention works, the third-party benchmark, the cost, and related methods. |

## How MoBA works

[MoBA](https://arxiv.org/abs/2502.13189) (Mixture of Block Attention):

1. Cut the keys into blocks, for example 64 tokens each.
2. Make one summary per block: the mean of its keys.
3. Each query scores the summaries and keeps the top-k blocks, plus its own block.
4. Run exact attention over only those tokens.

The cost per query is fixed by `top-k × block size`, not by the length of the text.

## Results

All results are from an M5 Max (128 GB) with PyTorch on MPS, float32.

### Speed

Full training step, 30M-parameter model, 65K tokens per step:

| Attention | Context | Time per step |
|---|---|---|
| Dense | 8K | 5.2 s |
| MoBA (top-8 of 64-token blocks) | 8K | 3.1 s |
| MoBA | 32K | 3.5 s |
| Dense | 32K | fails: the score table has 6.4 billion entries, more than MPS can index |

One attention layer, forward and backward, 12 heads, top-16 of 64-token blocks:

| Context | Dense | MoBA |
|---|---|---|
| 2K | 9 ms | 38 ms |
| 8K | 137 ms | 153 ms |
| 16K | out of memory | 311 ms |
| 64K | out of memory | 1,324 ms |

The MoBA cost grows linearly, and the dense cost grows with the square of the context. Below about 8K, MoBA is slower, because copying the picked blocks has a fixed cost.

### Tiny recall demo

The model reads 40 pairs ("k25 v33"), then answers questions ("k25 ?"). The text is 96 tokens in 12 blocks of 8, and MoBA reads its own block plus 1 picked block. Results from one run, on 512 new puzzles:

| Model | Right answers |
|---|---|
| Dense (reads everything) | 8% (did not "click" in this run; an earlier run clicked to 99%) |
| MoBA | 56% |
| MoBA, random picks | 42% |
| MoBA, own block only | 1.6% (chance) |

The last layer picked the block with the pair only 26% of the time, which is worse than random picks. When it did pick that block, it was right 100% of the time.

## Takeaways

1. **The cost of attention is the bottleneck for long context.** If you double the text, dense attention does four times the work.
2. **The idea is simple, but a fast kernel is difficult.** The paper's gate, where each token picks its own blocks, made a tiled GPU kernel compute almost every tile. Speed came only when each block shared one choice. This fork scores that choice with the previous block's mean query, so nothing sees the future.
3. **The speed-up is real, also on a laptop.** At 8K, MoBA was 1.7× faster than dense. It trained at 32K, where dense could not run.
4. **The weak part is to choose what to read.** A mean of keys blurs the one key that a query needs. Some newer designs learn the block summary instead ([Landmark Attention](https://arxiv.org/abs/2305.16300)). Others keep a few layers dense, as the MoBA paper did.
5. **Learning can come as a sudden "click".** The dense model stayed at 7% for 10,000 steps, then went to 99%.
6. **Models find routes that you did not design.** MoBA often answered correctly without the block that held the answer, because layer 1 had copied pairs into the hidden states of other tokens.
7. **Small tests can mislead in both directions.** Compare like with like, and do each run again before you trust it.

## Run it

```sh
# the demo (needs uv)
uv run demos/moba_demo.py          # from this folder

# the fork
cd nanogpt-moba
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy tiktoken pytest datasets tqdm
.venv/bin/python -m pytest
.venv/bin/python bench_attention.py --lengths 2048,8192,16384
```

[`nanogpt-moba/MOBA.md`](nanogpt-moba/MOBA.md) gives the training runs and their settings.

## Status

- The 8K dense-versus-MoBA PG-19 training runs have not run yet.
- The CUDA FlexAttention path is written and tested on CPU, but it has not run on a GPU.

## Credits

- nanoGPT by Andrej Karpathy, MIT license (kept in [`nanogpt-moba/LICENSE`](nanogpt-moba/LICENSE)).
- MoBA: Lu et al., [arXiv 2502.13189](https://arxiv.org/abs/2502.13189), [code](https://github.com/MoonshotAI/MoBA).
- The recall puzzle is a small version of MQAR from [Zoology](https://arxiv.org/abs/2312.04927).
- PG-19 books: [emozilla/pg19](https://huggingface.co/datasets/emozilla/pg19).
