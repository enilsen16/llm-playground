# Real attention heads inside GPT-2

Prints what each attention head in GPT-2 looks at, for a sentence you choose.

## Result

From one run on an Apple-silicon laptop:

Two well-known head types show up clearly: a previous-word head (layer 4, head 11) and a copy head (layer 5, head 5).

## Run

```sh
uv run attention_demo.py
```

- Downloads: GPT-2.
- Dependencies are in the script header, so `uv` installs them.
