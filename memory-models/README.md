# Three places knowledge can live: weights, context, or a memory model

A small, simplified version of MeMo ("Memory as a Model") next to RAG. A frozen "executive" model answers questions about 48 made-up facts: alone, with RAG (one document found by word matching and pasted in as a note), and with MeMo (a small memory model, distilgpt2 trained on the facts in about 20 seconds, writes the note). This is a teaching toy, not the method from the paper.

## Result

From one run on an Apple-silicon laptop:

Scores out of 24 (one-fact questions / two-fact questions): GPT-2 alone 0 / 0, RAG 7 / 0, MeMo 7 / 20. GPT-2 medium alone 0 / 0, RAG 19 / 0, MeMo 19 / 23.

## Run

```sh
uv run memo_demo.py
```

- Downloads: distilgpt2, GPT-2, GPT-2 medium.
- Dependencies are in the script header, so `uv` installs them.
