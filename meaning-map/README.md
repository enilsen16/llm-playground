# A meaning map forms from random coordinates

A tiny model starts with random coordinates (embeddings) for every word and practices one job: guess the next word in simple sentences. Nobody tells it which words are related, but related words move together on the map.

## Run

```sh
uv run meaning_map_demo.py
```

- Downloads: nothing (trains from scratch).
- Dependencies are in the script header, so `uv` installs them.
