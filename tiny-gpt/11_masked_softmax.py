# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""How much of t, r and a goes into the summary at r?"""

import torch

features = torch.tensor([[2., 6.], [4., 2.], [8., 4.]])
visible = torch.tril(torch.ones(3, 3, dtype=torch.bool))
scores = torch.zeros(3, 3)


def show(title, raw):
    shares = raw.softmax(dim=-1)
    summary = shares @ features
    print(f"\n{title}")
    # Show the middle step for these small example scores.
    amounts = raw[1].exp()
    total = amounts.sum()
    torch.testing.assert_close(amounts / total, shares[1])
    print("                 t        r        a")
    print("Score    " + " ".join(f"{v:8g}" for v in raw[1]))
    print("e^score  " + " ".join(f"{v:8.2f}" for v in amounts))
    print("Total = " + " + ".join(f"{v:.2f}" for v in amounts) + f" = {total:.2f}")
    for letter, amount, share in zip("tra", amounts, shares[1]):
        print(f"  {letter} gets {amount:.2f} / {total:.2f} = {share:.1%}")
    a, b = summary[1]
    print(f"Summary at r = [{a:.2f}, {b:.2f}]")
    return shares


unmasked = show("1. All zero scores allow a future letter to contribute", scores)
assert unmasked[1, 2] > 0

masked = scores.masked_fill(~visible, -torch.inf)
equal = show("2. Block future positions before softmax", masked)
previous = visible.float() / visible.sum(dim=1, keepdim=True)
torch.testing.assert_close(equal, previous)
print("All three rows match the earlier averaging method.")

# An illustrative score chosen by hand, with no training or sampling.
masked[1, 0] = 2
weighted = show("3. Give t a higher score at r", masked)
assert weighted[1, 0] > weighted[1, 1]
assert (weighted[~visible] == 0).all()
torch.testing.assert_close(weighted.sum(dim=1), torch.ones(3))
