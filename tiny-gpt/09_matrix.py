# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Use one matrix multiplication to average the letters seen so far."""

import torch


def show(title, features):
    print(f"\n{title}")
    all_ones = torch.ones(3, 3)
    visible = torch.tril(all_ones)
    shares = visible / visible.sum(dim=1, keepdim=True)
    for name, weights in [
        ("Sum all three", all_ones),
        ("Sum through this position", visible),
        ("Average through this position", shares),
    ]:
        result = weights @ features
        print(f"\n{name}")
        print("   Mixing weights      ×    Features    =   Result")
        for i in range(3):
            factors = row(weights[i], fractions=True)
            print(f"  {factors}     {row(features[i])}    {row(result[i])}")

    # Check against the previous lesson's loop, position by position.
    reference = torch.stack([features[:i].mean(dim=0) for i in range(1, 4)])
    torch.testing.assert_close(result, reference)
    changed = features.clone()
    changed[2] += 100
    torch.testing.assert_close((shares @ changed)[:2], result[:2])
    print("Matches the loop. Changing the third input leaves outputs 1 and 2 alone.")


def row(values, fractions=False):
    from fractions import Fraction

    cells = [str(Fraction(v).limit_denominator(3)) if fractions else f"{v:.2f}"
             for v in values.tolist()]
    return "[" + " ".join(cell.rjust(5) for cell in cells) + "]"


if __name__ == "__main__":
    show("First three letters of training (t, r, a)",
         torch.tensor([[2., 6.], [4., 2.], [8., 4.]]))
    show("Numbers from the video",
         torch.tensor([[2., 7.], [6., 4.], [6., 5.]]))
