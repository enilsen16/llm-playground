# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Check which letters can affect a single attention head at the t in east."""

import torch
from torch import nn


@torch.no_grad()
def main():
    torch.manual_seed(1337)
    torch.set_num_threads(1)
    words = ["eastward", "seatbelt", "trainers", "brothers"]
    letters = nn.Embedding(26, 32)
    positions = nn.Embedding(8, 32)
    key = nn.Linear(32, 16, bias=False)
    query = nn.Linear(32, 16, bias=False)
    value = nn.Linear(32, 16, bias=False)
    future = torch.ones(8, 8, dtype=torch.bool).triu(1)

    def head(batch, use_positions=True):
        ids = torch.tensor([[ord(c) - ord("a") for c in word] for word in batch])
        x = letters(ids)
        if use_positions:
            x = x + positions(torch.arange(8))
        scores = query(x) @ key(x).transpose(-2, -1)
        shares = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
        return shares @ value(x)

    for word in words:
        print(word[:4], "|", word[4:])
    print("\nCompare the 16 output numbers at position 4 (t) in east and seat.")
    for use_positions in (False, True):
        output = head(words, use_positions)
        east, seat = output[:2, 3]
        difference = (east - seat).abs().max()
        print(f"Position embeddings {'on ' if use_positions else 'off'}"
              f"   largest difference {difference:.6f}")
        if use_positions:
            assert not torch.allclose(east, seat)
        else:
            torch.testing.assert_close(east, seat)

    # Keep the same weights and change one source of information at a time.
    baseline = head(words)
    print("\nWhat can change the output at the t in eastward?")
    for label, batch, should_change in [
        ("Future letters (eastside)", ["eastside", *words[1:]], False),
        ("Another chunk (brothers to trainers)", [*words[:3], "trainers"], False),
        ("Earlier letters (westward)", ["westward", *words[1:]], True),
    ]:
        changed = head(batch)
        same = torch.allclose(baseline[0, 3], changed[0, 3])
        print(f"{label:38} {'unchanged' if same else 'changed'}")
        assert same == (not should_change)
        if not should_change:
            torch.testing.assert_close(baseline[0, :4], changed[0, :4])

    # Every chunk gives the same outputs on its own as it did in the batch.
    for i, word in enumerate(words):
        torch.testing.assert_close(baseline[i], head([word])[0])


if __name__ == "__main__":
    main()
