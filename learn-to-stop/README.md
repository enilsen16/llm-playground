# Fine-tune GPT-2 to answer and stop

GPT-2 only practiced on web pages, so it keeps writing. This demo fine-tunes it on 102 question-and-answer examples that each end with the end token. The model design does not change, only the practice material.

## Result

From one run on an Apple-silicon laptop:

After fine-tuning, GPT-2 answers and stops. Fine-tuning changes what the model is trying to do.

## Run

```sh
uv run learn_to_stop_demo.py
```

- Downloads: GPT-2.
- Time: about a minute.
- Dependencies are in the script header, so `uv` installs them.
