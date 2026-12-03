# Run a block of layers twice

GPT-2's middle four layers run a second time with the same weights, through a gate (one extra parameter) that sets how much the second pass may change the hidden states. The demo measures loss on unseen text before and after the same small amount of continued training.

## Result

From one run on an Apple-silicon laptop:

At this scale, looped and normal GPT-2 tie.

## Run

```sh
uv run loop_demo.py
```

- Downloads: GPT-2, WikiText-2.
- Time: about two minutes.
- Dependencies are in the script header, so `uv` installs them.
