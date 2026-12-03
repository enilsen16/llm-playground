# Why bigger models are smarter

Trains the same tiny Transformer at five sizes (8K to 4.8M parameters) on the same Wikipedia text, one character per token.

## Result

From one run on an Apple-silicon laptop:

Loss falls as the model grows. A big model on too little data memorizes it (overfits), so size and data must grow together.

## Run

```sh
uv run scaling_demo.py
```

- Downloads: WikiText-2.
- Time: about three minutes.
- Dependencies are in the script header, so `uv` installs them.
