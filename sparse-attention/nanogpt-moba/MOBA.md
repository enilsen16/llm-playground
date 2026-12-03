# MoBA sparse attention for nanoGPT

This fork adds MoBA (Mixture of Block Attention) and rotary position embeddings (RoPE) to nanoGPT. Use it to train a GPT-2-sized model with sparse attention at long context, and to compare it with dense attention on the same data and budget.

MoBA paper: <https://arxiv.org/abs/2502.13189>. Moonshot reference code: <https://github.com/MoonshotAI/MoBA>.

## How it works

1. The model cuts the keys into blocks of `moba_block_size` tokens (default 64).
2. Each block gets one summary vector: the mean of its keys.
3. The gate scores each query against each block summary and keeps the top `moba_topk` blocks. A query always keeps its own block, with a causal mask inside it. A query never keeps a future block.
4. Exact softmax attention runs only over the tokens in the kept blocks.

The gate has no parameters. The top-k choice is not differentiable. Queries and keys still learn through the attention that they take part in.

The gate still costs O(T² / block_size), so it is not linear. It is much cheaper than dense attention, but it is not what Subquadratic claims for SSA.

## Settings

| Setting | Values | Effect |
|---|---|---|
| `pos_emb` | `learned`, `rope` | `learned` is GPT-2's position table, which stops at `block_size`. Use `rope` for long context. |
| `attn` | `dense`, `moba` | Full causal attention, or MoBA. |
| `moba_block_size` | int, default 64 | Tokens per key block. |
| `moba_topk` | int, default 8 | Key blocks per query, including its own block. A query reads at most `topk × block_size` tokens. |
| `moba_gating` | `token`, `tile`, `recent` | See [Gating modes](#gating-modes). |
| `moba_impl` | `auto`, `flex`, `dense_mask` | See [Implementations](#implementations). |

## Gating modes

- `token` is the paper's gate: every query picks its own blocks. The flex kernel runs a 64-query tile against every block that any query in the tile picked. Neighboring queries pick different blocks, so the kernel runs 97–100% of the tiles and gives no speed-up. That share was measured on a trained 4-layer model at 1K context with top-4 of 16 blocks.
- `tile` is this fork's variant: all queries in a block share one choice. The gate scores that choice with the mean query of the *previous* block, so no query sees the future. The kernels then run only the picked blocks. The training configs use `tile`.
- `recent` is a baseline with no choice: each block reads itself and the `topk - 1` blocks just before it, a sliding window of blocks. It uses the same kernel and reads the same number of tokens as `tile`, so the gap between the two is what the picking adds.

Compare both modes if you want to know what the shared choice costs in quality.

## Implementations

- `gather` (`tile` and `recent` gating only) copies out the key blocks that each query block picked, then runs ordinary attention over them. It is plain PyTorch, so it trains on any device: CUDA, Apple GPU (MPS) or CPU. Time and memory are O(T × topk × block_size). This is the path to use on a Mac.
- `flex` uses PyTorch FlexAttention with a `BlockMask`, so the kernel does not compute skipped tiles. It is fast only under `torch.compile` on CUDA. Without compile, it falls back to an unfused kernel that stores all scores. PyTorch has no FlexAttention backward pass on CPU or MPS.
- `dense_mask` builds a (T, T) mask and calls PyTorch SDPA. It runs on any device but uses O(T²) memory, so it is only a correctness reference.
- `auto` picks `gather` for `tile` and `recent` gating. For `token` gating, it picks `flex` on CUDA and `dense_mask` on other devices.

## Quick start on a laptop

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy tiktoken pytest datasets tqdm
.venv/bin/python -m pytest                       # 53 pass; 2 CUDA-only tests skip on a Mac
.venv/bin/python data/shakespeare_char/prepare.py
.venv/bin/python train.py config/smoke_moba_shakespeare.py
.venv/bin/python train.py config/smoke_moba_shakespeare.py --attn=dense --out_dir=out-smoke-dense
```

Smoke results on an M5 Max (MPS), 500 steps at 1K context, one seed:

| Run | val loss |
|---|---|
| dense | 1.7255 |
| MoBA `token`, top-4 of 16 blocks | 1.7054 |
| MoBA `tile`, top-4 of 16 blocks | 1.6881 |

This run only shows that training works. Shakespeare at 1K context has no long-range structure to test.

## The experiment on a Mac (Apple GPU)

Dense attention can't train at 16K on an Apple GPU, so the Mac experiment is smaller: a 30M-parameter model (6 layers, 6 heads, 384 wide) on PG-19.

```sh
.venv/bin/python data/pg19/prepare.py --shards 1                 # 126M tokens
.venv/bin/python train.py config/mac_pg19_dense.py               # 8K context
.venv/bin/python train.py config/mac_pg19_moba.py                # 8K context, top-8 of 128 blocks
.venv/bin/python train.py config/mac_pg19_window.py              # 8K context, the 8 most recent blocks
.venv/bin/python train.py config/mac_pg19_moba.py --block_size=32768 --gradient_accumulation_steps=2 --out_dir=out-mac-moba-32k
.venv/bin/python eval_long.py --out_dir=out-mac-dense --lengths=1024,4096,8192
.venv/bin/python eval_long.py --out_dir=out-mac-moba --lengths=1024,4096,8192
.venv/bin/python eval_far.py --out_dirs=out-mac-dense,out-mac-moba,out-mac-window   # loss on tokens only far context can predict
```

Measured on an M5 Max (128 GB), float32. Each training step is 65K tokens:

| Run | Context | Time per step | 1,500 steps (~98M tokens) |
|---|---|---|---|
| Dense | 8K | 5.2 s | ~2 h 10 min |
| MoBA `tile` + `gather` | 8K | 3.1 s | ~1 h 20 min |
| MoBA `tile` + `gather` | 32K | 3.5 s | ~1 h 30 min |
| Dense | 32K | fails: the score table has 6.4 billion entries, more than MPS can index | — |

One attention layer, forward and backward (`bench_attention.py`, 12 heads, top-16 of 64-token blocks):

| Context | Dense | MoBA `gather` |
|---|---|---|
| 2K | 9 ms | 38 ms |
| 8K | 137 ms | 153 ms |
| 16K | out of memory | 311 ms |
| 64K | out of memory | 1,324 ms |

`gather` costs grow linearly with context, and dense costs grow with its square. Below about 8K, `gather` is slower, because copying the blocks has a fixed cost.

## The full experiment (CUDA)

1. Prepare the data. PG-19 is public-domain books, long enough to fill a 16K context.

   ```sh
   python data/pg19/prepare.py --shards 9     # ~126M tokens per shard, 23 in all; 9 covers the 1B-token configs
   ```

2. Check correctness and speed on the GPU before you spend compute on training.

   ```sh
   python -m pytest                           # includes the compiled-flex test
   python bench_attention.py                  # dense vs MoBA, 2K to 64K tokens
   python bench_attention.py --gating token   # shows why token gating is slow here
   ```

3. Train both models. They use the same model, data and budget. Only the attention is different.

   ```sh
   torchrun --standalone --nproc_per_node=8 train.py config/train_pg19_dense.py
   torchrun --standalone --nproc_per_node=8 train.py config/train_pg19_moba.py
   ```

   On one GPU, add `--gradient_accumulation_steps=32`.

4. Compare them.

   ```sh
   python eval_long.py --out_dir=out-pg19-dense
   python eval_long.py --out_dir=out-pg19-moba
   ```

   `eval_long.py` reports two results:
   - **Loss by position.** If a model uses its long context, its loss keeps falling at later positions.
   - **Passkey retrieval.** The script hides a 5-digit key in filler text and asks for it at the end, at each context length. Small models can score low here even with dense attention, so compare the two runs with each other.

## Limits

- Nothing in this fork has run on CUDA yet. The compiled flex path and its speed are not verified. The `gather` path is verified on CPU and MPS.
- The flex `BlockMask` uses one tile size for queries and keys (`moba_block_size`). FlexAttention kernels can need tiles of 128. If compile fails at 64, try `moba_block_size=128`.
- With `tile` gating, a block's choice comes from the block before it. This is a delay of one block. The paper's gate has no such delay.
- `generate()` runs the whole context again for each new token. There is no KV cache.
- MoBA has no attention dropout. Keep `dropout=0.0` with `attn='moba'`.
