# Tokens, embeddings, generation and training on GPT-2

A first look inside a real model (GPT-2, 124M parameters): how text becomes tokens, how tokens become embeddings on a "meaning map", how the model guesses the next token, what temperature changes, why a base model only autocompletes, and how one training step on a fact changes the model.

## Run

```sh
uv run basics_demo.py
```

- Downloads: GPT-2.
- Dependencies are in the script header, so `uv` installs them.
