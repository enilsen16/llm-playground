# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "numpy", "pillow"]
# ///
"""Lesson 5 demo: how a model reads an image.

Uses CLIP, a model trained on 400 million images with their captions. It has a vision
encoder (a Transformer that reads patches) and a text encoder, and both write onto
the same meaning map.

Part 1: an image is a grid of numbers.
Part 2: the image is cut into patches, and each patch becomes an embedding.
Part 3: images and captions land on one shared meaning map, so they can be matched.
Part 4: small details get lost when a big image is shrunk to fit.
Part 5: what an image costs in tokens.

Run:  uv run image_demo.py                 (takes about 20 seconds after the first download)
      uv run image_demo.py photo.jpg "a dog" "a cat" "a car"     (try your own image and captions)
"""
import sys

import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
NAME = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(NAME).to(DEVICE).eval()
processor = CLIPProcessor.from_pretrained(NAME)
SIZE = model.config.vision_config.image_size        # 224 pixels on each side
PATCH = model.config.vision_config.patch_size       # 32 pixels on each side
HIDDEN = model.config.vision_config.hidden_size     # 768 numbers in each embedding


def title(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


# ---------- the test images, drawn here so nothing has to be downloaded ----------

def canvas():
    image = Image.new("RGB", (SIZE, SIZE), "white")
    return image, ImageDraw.Draw(image)


def circle(colour="red"):
    image, draw = canvas()
    draw.ellipse([42, 42, 182, 182], fill=colour)
    return image


def square(colour="blue"):
    image, draw = canvas()
    draw.rectangle([47, 47, 177, 177], fill=colour)
    return image


def triangle(colour="green"):
    image, draw = canvas()
    draw.polygon([(112, 32), (192, 187), (32, 187)], fill=colour)
    return image


def word(text):
    image, draw = canvas()
    draw.text((112, 112), text, fill="black", anchor="mm", font_size=64)
    return image


def word_on_page(text, page):
    """The same word, always 64 pixels tall, in the middle of a white page `page` pixels wide."""
    image = Image.new("RGB", (page, page), "white")
    ImageDraw.Draw(image).text((page // 2, page // 2), text, fill="black", anchor="mm", font_size=64)
    return image


# ---------- measuring ----------

def match(images, captions):
    """For each image, the chance CLIP gives each caption (each row adds up to 100%)."""
    inputs = processor(text=captions, images=images, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        return model(**inputs).logits_per_image.softmax(dim=-1).cpu()


def table(names, images, captions):
    chances = match(images, captions)
    width = max(len(n) for n in names) + 2
    print("\n  " + " " * width + "".join(f"{c:>20}" for c in captions))
    for name, row in zip(names, chances):
        best = row.argmax()
        cells = "".join(f"{('>> ' if i == best else '') + format(float(v), '.0%'):>20}" for i, v in enumerate(row))
        print(f"  {name:<{width}}{cells}")


# ---------- your own image ----------

if len(sys.argv) > 1:
    own = Image.open(sys.argv[1]).convert("RGB")
    captions = sys.argv[2:] or ["a photo of a person", "a photo of an animal", "a photo of a building",
                                "a photo of food", "a screenshot of text"]
    title(f"YOUR IMAGE: {sys.argv[1]}  ({own.width} x {own.height} pixels)")
    for caption, chance in sorted(zip(captions, match([own], captions)[0]), key=lambda pair: -pair[1]):
        print(f"  {float(chance):>5.0%}  {'#' * round(float(chance) * 40):<40}  {caption}")
    sys.exit()

# ---------- part 1 ----------

red_circle = circle()
title("PART 1: AN IMAGE IS A GRID OF NUMBERS")
print(f"\n  The test image is a red circle on white, {SIZE} x {SIZE} pixels.")
print(f"  Each pixel is three numbers from 0 to 255: red, green, blue.")
print(f"    a white pixel in the corner:  {red_circle.getpixel((2, 2))}")
print(f"    a red pixel in the middle:    {red_circle.getpixel((112, 112))}")
print(f"  Total: {SIZE} x {SIZE} x 3 = {SIZE * SIZE * 3:,} numbers.")
print("\n  The image shrunk to 28 x 14 characters (# = red, . = white):\n")
small = red_circle.resize((28, 14))  # half as many rows, because characters are taller than they are wide
for y in range(14):
    print("    " + "".join("#" if small.getpixel((x, y))[1] < 128 else "." for x in range(28)))

# ---------- part 2 ----------

title("PART 2: PATCHES, THE TOKENS OF AN IMAGE")
side = SIZE // PATCH
print(f"\n  The image is cut into patches of {PATCH} x {PATCH} pixels: a {side} x {side} grid = {side * side} patches.")
print(f"  Each patch starts as {PATCH} x {PATCH} x 3 = {PATCH * PATCH * 3:,} numbers.")
pixels = processor(images=red_circle, return_tensors="pt")["pixel_values"].to(DEVICE)
with torch.no_grad():
    hidden = model.vision_model(pixel_values=pixels).last_hidden_state
print(f"\n  The vision encoder ({model.config.vision_config.num_hidden_layers} layers) gives back "
      f"{hidden.shape[1]} embeddings of {hidden.shape[2]} numbers each.")
print(f"  That is {side * side} patches plus 1 extra token that collects a summary of the whole image.")
print(f"  The first 6 numbers of the embedding for the top-left patch:")
print("    " + "  ".join(f"{v:.2f}" for v in hidden[0, 1, :6].tolist()))

# ---------- part 3 ----------

title("PART 3: ONE MEANING MAP FOR IMAGES AND TEXT")
print("\n  CLIP was never shown these drawings. Each row is one image, and each column is a caption.")
print("  The number is the chance CLIP gives that caption for that image. >> marks the best match.")
names = ["red circle", "blue square", "green triangle"]
table(names, [circle(), square(), triangle()],
      ["a red circle", "a blue square", "a green triangle"])
print("\n  Shape and colour are stored separately enough to be told apart. Same shape, new colours:")
table(["red circle", "blue circle", "green circle"], [circle("red"), circle("blue"), circle("green")],
      ["a red circle", "a blue circle", "a green circle"])
print("\n  CLIP also learned to read, because many of its training images had words in them:")
table(['image of "DOG"', 'image of "CAR"', 'image of "TREE"'], [word("DOG"), word("CAR"), word("TREE")],
      ["the word dog", "the word car", "the word tree"])

# ---------- part 4 ----------

title("PART 4: SMALL DETAILS GET LOST")
WORDS = ["DOG", "CAR", "TREE", "FISH", "BOAT", "HAND"]
print(f"\n  This vision encoder only accepts {SIZE} x {SIZE} pixels, so a bigger image is shrunk first.")
print(f"  The test: one of 6 words, always printed 64 pixels tall, on a bigger and bigger white page.")
print(f"  CLIP must say which word it is. Blind guessing scores 1 of 6.\n")
print(f"  {'page size':>12}  {'letter height after shrinking':>30}  {'words read correctly':>21}")
captions = [f"the word {w.lower()}" for w in WORDS]
for page in [224, 448, 896, 1792, 2400, 3584]:
    chances = match([word_on_page(w, page) for w in WORDS], captions)
    right = int((chances.argmax(dim=1) == torch.arange(len(WORDS))).sum())
    height = 64 * SIZE / page
    print(f"  {page:>9} px  {height:>27.0f} px  {right:>15} of {len(WORDS)}  {'#' * right * 4}")
print(f"\n  A patch is {PATCH} pixels wide. Once a whole word is a few pixels inside one patch, the encoder")
print("  cannot tell the words apart. Real models reduce this by using smaller patches and by cutting")
print("  a large image into several tiles, which costs more tokens (part 5).")

# ---------- part 5 ----------

title("PART 5: WHAT AN IMAGE COSTS IN TOKENS")
print("\n  Tokens = (image width / patch width) squared. Smaller patches see finer detail and cost more.")
print(f"\n  {'image size':>12}  {'patch size':>11}  {'tokens':>8}  {'attention work (tokens squared)':>33}")
for image_size, patch in [(224, 32), (224, 16), (336, 14), (672, 14), (1344, 14)]:
    tokens = (image_size // patch) ** 2
    print(f"  {image_size:>8} px  {patch:>8} px  {tokens:>8,}  {tokens * tokens:>33,}")
print("\n  For comparison, this sentence is about 12 tokens.")
