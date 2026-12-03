# How a model reads an image

Uses CLIP: an image is a grid of numbers, it is cut into 49 patches that become 50 embeddings, images and captions land on one shared meaning map so they can be matched, small text is lost when a big page is shrunk, and an image costs tokens.

## Run

```sh
uv run image_demo.py
```

- Downloads: CLIP (openai/clip-vit-base-patch32).
- Time: about 20 seconds after the first download.
- Dependencies are in the script header, so `uv` installs them.
