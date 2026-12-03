# Move facts from the page into the weights without forgetting

A simplified version of the first stage of a "sleep" framework. Ten made-up facts start in the context. During "sleep", the old weights are frozen, spare weights are unlocked, and the model learns to answer without the page like it did with the page, plus rehearsal of related old knowledge. It compares this with plain fine-tuning of every weight.

## Run

```sh
uv run sleep_demo.py
```

- Downloads: GPT-2, WikiText-2.
- Time: about two minutes.
- Dependencies are in the script header, so `uv` installs them.
