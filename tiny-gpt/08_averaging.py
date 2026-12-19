# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Trace a causal average over four independent eight-character sequences."""

import torch

words = ["training", "trainers", "triangle", "painting"]
# Two made-up features per character. No position information or training.
features = {
    "t": [2, 6], "r": [4, 2], "a": [8, 4], "i": [1, 7], "n": [5, 6],
    "g": [3, 1], "e": [6, 8], "s": [4, 4], "l": [7, 3], "p": [2, 8],
}
x = torch.tensor([[features[c] for c in word] for word in words], dtype=torch.float32)
batch, time, channels = x.shape
print(f"{batch} sequences × {time} positions × {channels} numbers per character")

averages = torch.empty_like(x)
for b in range(batch):
    for t in range(time):
        visible = x[b, : t + 1]
        averages[b, t] = visible.mean(dim=0)

print("\nPosition   Visible   Current pair   Average so far")
for t, c in enumerate(words[0]):
    a, b = averages[0, t]
    print(f"{t+1:8}   {words[0][:t+1]:8}  {str(features[c]):13}  [{a:.3f}, {b:.3f}]")

print("\nAt position 5, only the first five characters contribute.")
for word, row in zip(words, averages):
    a, b = row[4]
    print(f"{word[:5]} | {word[5:]}   average [{a:.1f}, {b:.1f}]")

# Future characters cannot change the first five averages.
assert torch.equal(averages[0, :5], averages[1, :5])
assert not torch.equal(averages[0, 5], averages[1, 5])
# Swapping a and i changes position 3 but disappears from the fifth average.
assert not torch.equal(averages[0, 2], averages[2, 2])
assert torch.equal(averages[0, 4], averages[2, 4])
assert averages[0, 4].tolist() == [4.0, 5.0]
print("\nCompare train and trian. Same letters, different order, same average.")
