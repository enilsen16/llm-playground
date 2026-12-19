# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Apply one table of shares to four separate sequences."""

import torch

words = ["training", "trainers", "triangle", "painting"]
features = {
    "t": [2, 6], "r": [4, 2], "a": [8, 4], "i": [1, 7], "n": [5, 6],
    "g": [3, 1], "e": [6, 8], "s": [4, 4], "l": [7, 3], "p": [2, 8],
}


def encode(batch):
    return torch.tensor([[features[c] for c in word] for word in batch], dtype=torch.float32)


x = encode(words)
batch, time, channels = x.shape
visible = torch.tril(torch.ones(time, time))
shares = visible / visible.sum(dim=1, keepdim=True)

# PyTorch reuses the same matrix for each sequence in the batch.
averages = shares @ x
print(f"{tuple(shares.shape)} × {tuple(x.shape)} → {tuple(averages.shape)}")
print("Position 5 shares:", " ".join(f"{v:.0%}" for v in shares[4]))

# Compare every pair with the original loop.
reference = torch.empty_like(x)
for b in range(batch):
    for t in range(time):
        reference[b, t] = x[b, : t + 1].mean(dim=0)
torch.testing.assert_close(averages, reference)
print(f"All {batch * time} pairs match the loop within rounding tolerance.")

# Change just the fifth letter of the first word.
edited = ["trailing", *words[1:]]
new_averages = shares @ encode(edited)
changed = (~torch.isclose(averages, new_averages)).any(dim=-1)
expected = torch.zeros_like(changed)
expected[0, 4:] = True
assert torch.equal(changed, expected)

print("\nA star marks a position whose average changed.")
print("Before     After      1 2 3 4 5 6 7 8")
for old, new, row in zip(words, edited, changed):
    print(f"{old}   {new}   " + " ".join("*" if flag else "." for flag in row))
for word, result in [(words[0], averages), (edited[0], new_averages)]:
    a, b = result[0, 4]
    print(f"{word[:5]} → [{a:.1f}, {b:.1f}] at position 5")
