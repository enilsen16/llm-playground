# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Three jobs for the same bigram row. Only the last one changes weights."""

import math
import random

letters = "tgd"
# The row for "a" starts with chances of 60%, 30% and 10%.
weights = [math.log(p) for p in (0.6, 0.3, 0.1)]


def probabilities():
    values = [math.exp(w) for w in weights]
    total = sum(values)
    return [v / total for v in values]


def grade(word):
    target = letters.index(word[-1])
    chance = probabilities()[target]
    loss = -math.log(chance)
    print(f"Book says {word}   chance of {word[-1]} = {chance:.1%}   loss = {loss:.2f}")


print("Evaluate before making any picks")
grade("bad")

print("\nGenerate ten independent endings for ba")
rng = random.Random(1337)
picks = rng.choices(letters, weights=probabilities(), k=10)
print(" ".join("ba" + letter for letter in picks))
grade("bad")

print("\nChange only the answer key")
grade("bat")

print("\nTrain once on bad, then grade bad again")
# For softmax with cross-entropy, each gradient is the predicted
# probability minus 1 for the correct ending, or minus 0 otherwise.
for i, chance in enumerate(probabilities()):
    gradient = chance - int(letters[i] == "d")
    weights[i] -= gradient  # One gradient descent step at learning rate 1.
grade("bad")
