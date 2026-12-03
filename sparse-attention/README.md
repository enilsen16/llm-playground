# Sparse attention experiments

These are small experiments to learn how sparse attention makes long context cheaper. Each token reads only a few picked blocks of earlier text, not every earlier token. Everything here runs on one Apple-silicon laptop. No CUDA is necessary.

## Contents

| Path | What it is |
|---|---|
| [`nanogpt-moba/`](nanogpt-moba/) | A fork of [nanoGPT](https://github.com/karpathy/nanoGPT) with MoBA sparse attention, rotary positions, PG-19 book data, benchmarks and tests. See [`nanogpt-moba/MOBA.md`](nanogpt-moba/MOBA.md). |
| [`demos/moba_demo.py`](demos/moba_demo.py) | A demo in one file (about 4 minutes): a tiny model solves a recall puzzle with MoBA. The demo prints which blocks the model picked. |
| [`demos/needle_demo.py`](demos/needle_demo.py) | A demo in one file (about 2 minutes): facts hide in 1024 tokens of noise. Dense, a sliding window and MoBA try to find them. The demo prints which blocks MoBA read, and how block size changes what it finds. |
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

### PG-19 books, 8K context

The same 30M-parameter model, trained for 1500 steps (98M tokens) on one PG-19 shard. One run of each:

| Attention | Final val loss |
|---|---|
| Dense (reads all earlier tokens) | 4.287 |
| MoBA (top-8 of 64-token blocks, 512 tokens read per query) | 4.254 |
| Sliding window (the 8 most recent 64-token blocks, 512 tokens) | 4.227 |

The sliding window uses the same kernel and reads the same number of tokens as MoBA. Only the choice of blocks is different. The order window, MoBA, dense was the same at every checkpoint and at every position in the text, also in the first 128 tokens, where all three models see the same context:

| Position in the text | Dense | MoBA | Window |
|---|---|---|---|
| 0–128 | 4.141 | 4.111 | 4.067 |
| 256–512 | 3.798 | 3.756 | 3.729 |
| 1K–2K | 3.947 | 3.921 | 3.891 |
| 4K–8K | 4.172 | 4.141 | 4.110 |

The gaps are small: 0.027 between MoBA and the window, and 0.06 between dense and the window. For models of this size, a second training run with a different seed often moves the final loss by about 0.01 to 0.03. Each model trained only once, so the three results are a tie within run-to-run noise. The order is consistent, but it could come from one lucky or unlucky run. A second seed would show if it holds.

The results support two conclusions. First, reading 512 of 8K tokens cost no quality against dense. Second, MoBA's picks gave no measurable benefit over the most recent blocks, so the run could not test the block selection. The gaps are also not long-context effects, because they are the same in the first 128 tokens. Passkey retrieval is 0% for all three. To see the picks help, see the needle demo.

#### Tokens that only far context can predict

Average loss hides long-range use, because most tokens can be predicted from the last few sentences. [`eval_far.py`](nanogpt-moba/eval_far.py) sorts each target token by where it last appeared in the context. A "far repeat" appeared earlier, but only more than 512 tokens back, for example a name that comes back. The window can never see the earlier copy. Dense can always see it. Mean loss per token, on 200 samples of 8K tokens:

| Tokens | Share | Dense | MoBA | Window |
|---|---|---|---|---|
| New (not earlier in the context) | 25% | 6.969 | 6.914 | 6.875 |
| Near repeat (in the last 512 tokens) | 60% | 2.795 | 2.773 | 2.745 |
| Far repeat (only more than 512 tokens back) | 15% | 5.428 | 5.391 | 5.368 |

Difference from the window, with two standard errors over the samples:

| Tokens | Dense | MoBA |
|---|---|---|
| New | +0.095 ± 0.004 | +0.040 ± 0.006 |
| Near repeat | +0.050 ± 0.003 | +0.028 ± 0.003 |
| Far repeat | +0.060 ± 0.004 | +0.023 ± 0.005 |

Dense is worse than the window also on far repeats, where only dense can see the earlier copy. So these models did not learn to use distant text, and MoBA's picks had nothing useful to bring in. The largest gap is on new tokens, where no context can help. So the gaps come from the quality of each trained model, not from what each model reads. The error bars cover only the choice of samples. They do not cover the run-to-run noise of training.

### Needle demo

Four facts ("k7 is v2") hide in 1024 tokens of random noise, and the model is asked each key. Layer 1 reads only its own 16-token block in every model. Layer 2 differs. Results from one run, on 512 new puzzles:

| Layer 2 | Right answers |
|---|---|
| Dense (reads everything) | 98% |
| Window (last 48 tokens only) | 8% (chance is 6%) |
| MoBA, trained from scratch | 17% |
| Dense model, switched to MoBA (reads 48 of 1024 tokens) | 42% |
| The same, with random block picks | 10% |

The switched model read the block with the fact 41% of the time, against about 6% for random picks. With the same 48-token budget, smaller blocks give sharper summaries:

| Block size × blocks read | Right answers | Read the fact's block |
|---|---|---|
| 4 × 12 | 98% | 97% |
| 8 × 6 | 79% | 79% |
| 16 × 3 | 42% | 41% |
| 32 × 2 | 28% | 26% |

MoBA trained from scratch gets stuck because its block choice has no gradient. It learns to match keys only in blocks that it already reads, and it reads the right block only after it matches keys. In this puzzle, the only clue is one exact key in pure noise, which is the worst case for this problem. The MoBA paper trained models from scratch on real text and matched full attention.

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
3. **The speed-up is real, also on a laptop, and it costs no quality.** At 8K, MoBA was 1.7× faster than dense per training step, and it trained at 32K, where dense could not run. On PG-19 books, MoBA matched dense (val loss 4.254 against 4.287) while it read 1/16 of the context. A plain sliding window with the same budget was as good (4.227, a tie within run-to-run noise).
4. **At this size, the choice of blocks does not matter.** A sliding window that reads only the 512 most recent tokens tied MoBA and dense. This was also true on "far repeats": tokens whose earlier copy is only more than 512 tokens back. Dense can see those copies, and it was still not better there. A 30M-parameter model trained on 98M tokens has not learned to use distant text, so MoBA's picks had nothing useful to bring in. The papers agree: [NSA](https://arxiv.org/abs/2502.11089) showed its benefit with a 27B model trained on 260B tokens, and in the [MoBA](https://arxiv.org/abs/2502.13189) scaling runs, the gap to full attention on long-context loss became smaller as the models became larger.
5. **The selection works when distant text is the only way to the answer.** In the needle demo, MoBA read 5% of the text and found the block with the fact 41% of the time, against 6% for random picks. A sliding window with the same budget could only guess.
6. **The weak part is the block summary.** A mean of keys blurs the one key that a query needs. With the same budget, blocks of 4 tokens found the fact 97% of the time, and blocks of 16 found it 41% of the time. Some newer designs learn the block summary instead ([Landmark Attention](https://arxiv.org/abs/2305.16300)). Others keep a few layers dense, as the MoBA paper did.
7. **A selector without its own training signal can get stuck.** The block choice has no gradient. The model learns to match keys only in blocks that it already reads, and it reads the right block only after it matches keys. Trained from scratch on the needle puzzle, MoBA got stuck at 17%. A trained dense model that was switched to MoBA worked. Real systems start from a dense model, or give the selector its own training signal, as DeepSeek's sparse attention does.
8. **The training recipe matters as much as the design.** On 1024-token texts, dense did not learn the needle puzzle in 15,000 steps. When it trained on 128-token texts first, it got 98% after about 3,000 steps. Learning can also come as a sudden "click": in the recall demo, dense stayed at 7% for 10,000 steps, then went to 99%.
9. **Models use every flaw in the setup.** In the recall demo, MoBA answered correctly without the block that held the answer, because layer 1 had copied pairs into the hidden states of other tokens. In the needle demo, the model learned false facts from the question format. Controls found each problem: random picks, own block only, and a window with the same budget.
10. **A good test needs a baseline that can fail.** The sliding window showed that the PG-19 result was about local text, not about MoBA's picks. Random picks showed when the picks really mattered. Tokens with no earlier copy showed that the loss gaps came from the quality of each trained model, not from what each model reads. Without these controls, "MoBA matches dense" looks like more than it is.
11. **Small gaps need careful words.** Gaps of 0.03 in loss are within the run-to-run noise of training, so a result from one run is a tie with a lean, not a win. Error bars over the eval samples do not include the noise of training. Do each run again before you trust it: the needle result for 16-token blocks was 56% in one run and 40% in the next.

In short: sparse attention saves compute and costs nothing at small scale. Its long-context benefit shows only after a model is large enough to use distant text. On a laptop, you can see that benefit only in a puzzle that needs distant text, such as the needle demo.

## Run it

```sh
# the demo (needs uv)
uv run demos/moba_demo.py          # from this folder
uv run demos/needle_demo.py

# the fork
cd nanogpt-moba
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy tiktoken pytest datasets tqdm
.venv/bin/python -m pytest
.venv/bin/python bench_attention.py --lengths 2048,8192,16384
```

[`nanogpt-moba/MOBA.md`](nanogpt-moba/MOBA.md) gives the training runs and their settings.

## Status

- The CUDA FlexAttention path is written and tested on CPU, but it has not run on a GPU.

## Credits

- nanoGPT by Andrej Karpathy, MIT license (kept in [`nanogpt-moba/LICENSE`](nanogpt-moba/LICENSE)).
- MoBA: Lu et al., [arXiv 2502.13189](https://arxiv.org/abs/2502.13189), [code](https://github.com/MoonshotAI/MoBA).
- The recall puzzle is a small version of MQAR from [Zoology](https://arxiv.org/abs/2312.04927).
- PG-19 books: [emozilla/pg19](https://huggingface.co/datasets/emozilla/pg19).
