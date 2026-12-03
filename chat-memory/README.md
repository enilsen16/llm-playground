# How a chat "remembers" you

Uses a small chat model (Qwen2.5-1.5B-Instruct) to show the hidden chat script, the marker tokens around each turn, memory by rereading the whole conversation, the chance of the end token, and what a system prompt changes.

## Run

```sh
uv run chat_memory_demo.py
```

- Downloads: Qwen2.5-1.5B-Instruct.
- Dependencies are in the script header, so `uv` installs them.
