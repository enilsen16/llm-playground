# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Follow one query at the r in tra. Change one letter and compare."""

import torch

# These tiny, hand-picked vectors stand in for the outputs of two learned
# projections. Use the video's initial dot products, before scaling.
query_r = torch.tensor([1., 2.])
keys = {
    "t": [1., 1.],
    "b": [1., -1.],
    "r": [1., 0.],
    "a": [2., 2.],
    "y": [0., 0.],
}


def trace(text):
    print(f"\n{text}   query at r = [1, 2]")
    key_rows = torch.tensor([keys[c] for c in text])
    scores = query_r @ key_rows.T
    future = torch.arange(len(text)) > 1
    shares = scores.masked_fill(future, -torch.inf).softmax(dim=-1)

    for c, key, score, share in zip(text, key_rows, scores, shares):
        math = f"1 × {key[0]:g} + 2 × ({key[1]:g})"
        print(f"  Key for {c}   {math} = {score:g}   share {share:.1%}")
        torch.testing.assert_close(score, (query_r * key).sum())
    assert shares[2] == 0
    torch.testing.assert_close(shares.sum(), torch.tensor(1.))
    return shares


if __name__ == "__main__":
    original = trace("tra")
    different_past = trace("bra")
    different_future = trace("try")
    assert original[0] > original[1]
    assert different_past[0] < different_past[1]
    torch.testing.assert_close(original, different_future)
    print("\nChanging the past changed the shares. Changing the future did not.")
