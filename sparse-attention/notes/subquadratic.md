# Subquadratic and SubQ Savant

Notes from December 2026, from the company's site, a third-party benchmark report and related papers. The company supplied most of the numbers.

## What it is

[Subquadratic](https://subq.ai/) sells **SubQ Savant**, a language model with a 4M-token context window. It has an OpenAI-compatible API (model `subq-savant-1.4`) and is not on OpenRouter. The company also has **SubQ Snap**, a "decision model", which is available on Baseten.

## How it works (company description)

1. Dense attention compares each token with every other token, so the cost grows with the square of the length.
2. **Subquadratic Sparse Attention (SSA)** selects positions by content for each query, then computes exact attention over only those positions. The company says: "It does not approximate attention."
3. The company says that selection and attention both scale linearly, so the compute per token stays the same at any length.
4. The model trains with SSA from the start, not as a dense model that is made sparse after training. Post-training includes long-context retrieval data, repository-scale coding reinforcement learning, and calibration so that the model abstains when evidence is weak.

## How it differs from other sparse attention

Selection by content, trained from the start, is not new:

- DeepSeek [NSA](https://arxiv.org/abs/2502.11089) combines compressed blocks, selected blocks and a sliding window.
- DeepSeek Sparse Attention uses a small "indexer" that scores every earlier token, then attends to the top 2,048 ([NVIDIA cuDNN docs](https://docs.nvidia.com/cudnn/fe-oss-apis/dsa)).
- Moonshot [MoBA](https://arxiv.org/abs/2502.13189) picks the top-k blocks by the mean of their keys.

In those designs, the selector still looks at all earlier tokens, so it stays quadratic with a smaller constant ([arXiv 2512.03494](https://arxiv.org/pdf/2512.03494)). At 512K–1M tokens, the selector is a large part of the latency ([NVIDIA research](https://research.nvidia.com/labs/nemotron/spin/)). **Subquadratic's claim is that its selector is linear too.** The company has not published how it does this.

## Third-party benchmark (Appen)

Appen published an 8-page [report](https://www.appen.com/whitepapers/benchmarking-subquadratics-latest-model-ssa-kernel). **Subquadratic paid for the report** ("Appen was engaged by Subquadratic"). Appen used the API for benchmarks, and reviewed the kernel code for the speed tests.

| Test | Result | Setup |
|---|---|---|
| Wall-clock vs FlashAttention-2 | 6.88× at 128K → 56.2× at 1M (381 ms vs 21.4 s) | B200, mean of 5 runs |
| FLOPs vs dense | 7.9× at 128K → 62.8× at 1M | Formula count, checked with the PyTorch profiler to within 0.7–3.9% |
| RULER | 95.6% | 128K, 100 samples per task, graded by an LLM |
| MRCR, 8 needles | 86.2% | 512K–1M tokens, 100 samples |
| SWE-Bench Verified | 81.8% | Extended thinking |

What the report does not cover:

- Nothing above 1M tokens, so the 4M-token claims are not tested.
- No model version, and no other models on the same accuracy tests.
- No repeats or error bars for accuracy.
- Retrieval with several keys falls: 96% with 2 keys, 83% with 4, 68% with 8.

SSA latency grew 7.95× for 8× more context, and that time includes the selection step. This is evidence for linear scaling up to 1M tokens.

## Quality and cost

The company's own benchmarks put Savant behind Claude Sonnet 5.5 on GPQA (92.4 vs 95.6), DeepSWE (66.4 vs 71.0) and Fin-RATE (52.2 vs 64.8). It is close to Sonnet on long-context retrieval. Its main advantage is price and context length.

| Per 1M tokens | SubQ Savant | Claude Sonnet 5.5 | Claude Haiku 5.5 |
|---|---|---|---|
| Input | $0.10 | $2.00 | $0.10 (≤100K-token prompts), $0.50 above |
| Output | $0.50 | $10.00 | $0.50 (≤100K-token prompts), $2.50 above |
| Cached input | $0.01 | $0.10 | — |
| Context | 4M | 1M | 1M |

On Subquadratic's chart, Haiku 5.5 shows only its price for prompts above 100K tokens. For short prompts, Haiku 5.5 costs the same as Savant. Different tokenizers, and the retries a weaker model needs, also change the real cost of a task.
