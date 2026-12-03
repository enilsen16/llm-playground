# Store GPT-2 with fewer bits

Rounds every weight matrix of GPT-2 from 32 bits down to 16, 8, 6, 4, 3, 2 and 1 bits, then measures size, loss on unseen text, and what the model writes. Compares three ways to round at 4 bits.

## Result

From one run on an Apple-silicon laptop:

Loss at 4 bits, against 4.20 at 32 bits: crude rounding (one scale per matrix) 17.40, careful rounding (one scale per 64 weights) 7.35, targeted rounding (careful, with the token embeddings kept at 8 bits) 4.35.

## Run

```sh
uv run quantization_demo.py
```

- Downloads: GPT-2, WikiText-2.
- Time: about a minute.
- Dependencies are in the script header, so `uv` installs them.
