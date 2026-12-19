# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Keep one head fixed and change which letters the a in cat can read."""

import torch
from torch import nn


@torch.no_grad()
def main():
    torch.manual_seed(1337)
    torch.set_num_threads(1)
    letters = nn.Embedding(26, 32)
    positions = nn.Embedding(8, 32)
    key = nn.Linear(32, 16, bias=False)
    query = nn.Linear(32, 16, bias=False)
    value = nn.Linear(32, 16, bias=False)

    def embed(word):
        ids = torch.tensor([ord(c) - ord("a") for c in word])
        return letters(ids) + positions(torch.arange(len(word)))

    # At position 2, keep the same query in every experiment.
    q = query(embed("cat")[1])

    def read(source, *, causal=False):
        x = embed(source)
        scores = key(x) @ q  # Unscaled for this checkpoint in the video.
        if causal:
            scores[2:] = -torch.inf
        shares = scores.softmax(dim=0)
        result = shares @ value(x)
        torch.testing.assert_close(shares.sum(), torch.tensor(1.))
        assert result.shape == (16,)
        labels = []
        for c, w in zip(source, shares):
            share = "blocked" if w == 0 else "<0.1%" if w < .001 else f"{w:.1%}"
            labels.append(f"{c} {share}")
        print("  ", "  ".join(labels))
        return result

    # cat and car have the same a at the same position in this first layer.
    torch.testing.assert_close(q, query(embed("car")[1]))
    print("Causal self-attention at a")
    causal = read("cat", causal=True)
    torch.testing.assert_close(causal, read("car", causal=True))
    print("  Changing a future letter left all 16 outputs unchanged.")

    print("Bidirectional self-attention at a")
    full = read("cat")
    assert not torch.allclose(full, read("car"))
    print("  Changing a later letter changed the output.")

    # This deliberately paired source stands in for an encoder's output.
    # These random weights illustrate routing, not translation.
    print("Cross-attention from a to a separate word")
    cross = read("gato")
    assert not torch.allclose(cross, read("pato"))
    print("  Changing the paired source changed the output.")


if __name__ == "__main__":
    main()
