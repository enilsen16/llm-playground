# LLM playground

Small experiments that I use to learn how large language models work. Each folder is one experiment with its own README. The folders are in the order that I made them, from basics to newer ideas. Everything runs on one Apple-silicon laptop.

Most experiments are one Python file with its dependencies in the header. To run one, use [uv](https://docs.astral.sh/uv/):

```sh
cd attention
uv run attention_demo.py
```

| Folder | What it shows |
|---|---|
| [`basics/`](basics/) | Tokens, embeddings, generation and training on GPT-2 |
| [`meaning-map/`](meaning-map/) | A meaning map forms from random coordinates |
| [`attention/`](attention/) | Real attention heads inside GPT-2 |
| [`chat-memory/`](chat-memory/) | How a chat "remembers" you |
| [`learn-to-stop/`](learn-to-stop/) | Fine-tune GPT-2 to answer and stop |
| [`scaling/`](scaling/) | Why bigger models are smarter |
| [`quantization/`](quantization/) | Store GPT-2 with fewer bits |
| [`images/`](images/) | How a model reads an image |
| [`agents/`](agents/) | An agent loop you can watch |
| [`memory-models/`](memory-models/) | Three places knowledge can live: weights, context, or a memory model |
| [`sleep-consolidation/`](sleep-consolidation/) | Move facts from the page into the weights without forgetting |
| [`loop-transformer/`](loop-transformer/) | Run a block of layers twice |
| [`reversal-curse/`](reversal-curse/) | Teach "A is B", test "B is A" |
| [`sparse-attention/`](sparse-attention/) | How sparse attention (MoBA) makes long context cheaper: a nanoGPT fork, a tiny recall demo, and notes on Subquadratic's SubQ model |
| [`gradient-descent/`](gradient-descent/) | How training sets a weight: loss, slope, learning rate, by hand |
