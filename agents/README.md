# An agent loop you can watch

The model only writes text. This file is the harness: an ordinary program that reads the model's text, runs a tool when the text asks for one (a calculator and a letter counter), and adds the tool result to the context. Each step of the loop is printed.

## Result

From one run on an Apple-silicon laptop:

Without tools, the model gets the sum wrong. With tools, it first tries to put one tool inside the other, gets an error back as a tool result, and recovers.

## Run

```sh
uv run agent_demo.py
```

- Downloads: Qwen2.5-7B-Instruct, 4-bit, on MLX (Apple silicon only).
- Dependencies are in the script header, so `uv` installs them.
