# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy"]
# ///
"""Watch a meaning map form from scratch.

A tiny model starts with random coordinates for every word. It practices one job,
guessing the next word, on simple sentences. Nobody tells it which words are related.

Run:  uv run meaning_map_demo.py
"""
import random

import torch

random.seed(0)
torch.manual_seed(0)

GROUPS = {
    "dogs": ["dog", "puppy"],
    "cats": ["cat", "kitten"],
    "foods": ["pizza", "pasta", "burger", "soup"],
    "royals": ["king", "queen", "prince", "princess"],
    "cities": ["paris", "london", "tokyo", "rome"],
}
# Each group shows up in its own kinds of sentences. {x} is a word from the group.
TEMPLATES = {
    "dogs": ["the {x} barked loudly", "my {x} chased the ball", "the {x} ran outside",
             "the {x} slept all day", "a {x} wagged its tail"],
    "cats": ["the {x} meowed loudly", "my {x} chased the mouse", "the {x} ran outside",
             "the {x} slept all day", "a {x} licked its paw"],
    "foods": ["the {x} tasted great", "the {x} was delicious", "we ate {x} for dinner",
              "she cooked {x} for lunch", "the {x} smelled good"],
    "royals": ["the {x} ruled the kingdom", "the {x} wore a crown", "a {x} lived in the castle",
               "the {x} gave a speech", "we bowed to the {x} today"],
    "cities": ["{x} is a big city", "we flew to {x} yesterday", "{x} has many museums",
               "she lives in {x} now", "the train to {x} was late"],
}

sentences = []
for _ in range(3000):
    group = random.choice(list(GROUPS))
    sentences.append(random.choice(TEMPLATES[group]).format(x=random.choice(GROUPS[group])).split())

words = sorted({w for s in sentences for w in s})
number = {w: i for i, w in enumerate(words)}
# Training pairs: (a word, the word that came next).
pairs = [(number[a], number[b]) for s in sentences for a, b in zip(s, s[1:])]
current = torch.tensor([a for a, _ in pairs])
following = torch.tensor([b for _, b in pairs])

# The whole model: coordinates for each word, then knobs that turn them into a guess.
COORDINATES = 12
word_map = torch.nn.Embedding(len(words), COORDINATES)
guesser = torch.nn.Linear(COORDINATES, len(words))
knobs = list(word_map.parameters()) + list(guesser.parameters())
nudge = torch.optim.Adam(knobs, lr=0.02)


def closeness(a, b):
    table = word_map.weight.detach()
    return float(torch.cosine_similarity(table[number[a]], table[number[b]], dim=0))


def neighbors(word, count=3):
    others = [w for group in GROUPS.values() for w in group if w != word]
    return sorted(others, key=lambda w: -closeness(word, w))[:count]


def report(label, loss):
    print(f"\n--- {label} (how wrong: {loss:.2f}) ---")
    for word in ["dog", "cat", "pizza", "king", "paris"]:
        print(f"  {word:>6} is closest to: " + ", ".join(neighbors(word)))
    print(f"  closeness (1 = same spot, 0 = unrelated):  dog~puppy {closeness('dog', 'puppy'):+.2f}"
          f"   dog~cat {closeness('dog', 'cat'):+.2f}   dog~pizza {closeness('dog', 'pizza'):+.2f}")


def draw_map():
    """Squash the 12 coordinates down to 2 so we can draw the map."""
    names = [w for group in GROUPS.values() for w in group]
    table = word_map.weight.detach()[[number[w] for w in names]]
    table = table - table.mean(0)
    _, _, directions = torch.pca_lowrank(table, q=2)
    flat = table @ directions
    flat = (flat - flat.min(0).values) / (flat.max(0).values - flat.min(0).values)
    width, height = 68, 18
    grid = [[" "] * (width + 10) for _ in range(height + 1)]
    for name, (x, y) in zip(names, flat.tolist()):
        row, col = round(y * height), round(x * width)
        while any(c != " " for c in grid[row][max(col - 1, 0):col + len(name) + 1]):
            row = (row + 1) % (height + 1)
        grid[row][col:col + len(name)] = name
    print("\n".join("  |" + "".join(r).rstrip() for r in grid))


print(f"{len(sentences)} practice sentences, {len(words)} different words, "
      f"{sum(k.numel() for k in knobs)} knobs.")
print("Examples: " + " / ".join(" ".join(s) for s in sentences[:3]))

checkpoints = {0: "BEFORE TRAINING: random coordinates", 20: "After 20 rounds",
               100: "After 100 rounds", 800: "After 800 rounds"}
for round_number in range(801):
    loss = torch.nn.functional.cross_entropy(guesser(word_map(current)), following)
    if round_number in checkpoints:
        report(checkpoints[round_number], loss.item())
    nudge.zero_grad()
    loss.backward()
    nudge.step()

print("\nTHE FINISHED MAP (12 coordinates squashed to 2 so it fits on screen):\n")
draw_map()
print("\nNobody told the model which words belong together. It only practiced guessing")
print("the next word, and words used in the same ways drifted to the same place.")
