# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""One attention head, from queries and keys to a grid of shares."""

import argparse

import torch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position", type=int, choices=range(1, 9), default=2)
    row = parser.parse_args().position - 1

    # Random inputs and untrained projections, as in the video.
    torch.manual_seed(1337)
    x = torch.randn(4, 8, 32)
    key_layer = torch.nn.Linear(32, 16, bias=False)
    query_layer = torch.nn.Linear(32, 16, bias=False)
    keys = key_layer(x)
    queries = query_layer(x)

    # Use the unscaled dot products introduced at this point in the lesson.
    scores = queries @ keys.transpose(-2, -1)
    future = torch.ones(8, 8, dtype=torch.bool).triu(1)
    shares = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    assert scores.shape == (4, 8, 8)
    torch.testing.assert_close(shares.sum(-1), torch.ones(4, 8))
    assert (shares[:, future] == 0).all()

    print("Input:", tuple(x.shape))
    print("Queries:", tuple(queries.shape), "Keys:", tuple(keys.shape))
    print("Scores:", tuple(scores.shape), "— one grid per sequence")
    print(f"\nSequence 1, query at position {row + 1}")
    print("Key    Dot product   Attention share")
    for col in range(8):
        # One 16-number query meets one 16-number key.
        score = (queries[0, row] * keys[0, col]).sum()
        torch.testing.assert_close(score, scores[0, row, col])
        label = "  blocked" if col > row else ""
        print(f"{col+1:3}    {score:11.4f}   {shares[0, row, col]:15.1%}{label}")

    print("\nSequence 1, all eight queries. Dashes mark future positions.")
    print("Key → " + "".join(f"{i:>7}" for i in range(1, 9)))
    for i, weights in enumerate(shares[0]):
        cells = [f"{w:7.1%}" if j <= i else "      —" for j, w in enumerate(weights)]
        print(f"Q{i+1}    " + "".join(cells))


if __name__ == "__main__":
    main()
