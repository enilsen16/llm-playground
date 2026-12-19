# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Replay Part 19 with scaling, keeping the letters and weights fixed."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self, head_size=16, block_size=8):
        super().__init__()
        self.key = nn.Linear(32, head_size, bias=False)
        self.query = nn.Linear(32, head_size, bias=False)
        self.value = nn.Linear(32, head_size, bias=False)
        allowed = torch.ones(block_size, block_size, dtype=torch.bool).tril()
        self.register_buffer("allowed", allowed)

    def forward(self, x, *, scale=True, causal=True):
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1)
        if scale:
            scores = scores / math.sqrt(k.size(-1))
        if causal:
            size = x.size(1)
            scores = scores.masked_fill(~self.allowed[:size, :size], -torch.inf)
        shares = scores.softmax(dim=-1)
        return shares @ v, scores, shares


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(1337)
    letters = nn.Embedding(26, 32)
    positions = nn.Embedding(8, 32)
    head = Head()
    word = "cat"
    ids = torch.tensor([[ord(c) - ord("a") for c in word]])
    x = letters(ids) + positions(torch.arange(len(word)))
    print("At a in cat, same untrained head. Each key has 16 numbers.")
    print("Trainable weights:", sum(p.numel() for p in head.parameters()))
    print("Fixed buffer:", tuple(head.allowed.shape), "causal mask")

    for causal in (False, True):
        print("\n" + ("Causal (GPT)" if causal else "All three letters visible"))
        _, raw, before = head(x, scale=False, causal=causal)
        output, scaled, after = head(x, causal=causal)
        print("Letter     Raw    Raw / 4    Before    After")
        for i, c in enumerate(word):
            if causal and i > 1:
                print(f"{c:>6}    blocked in both runs")
                continue
            print(f"{c:>6} {raw[0,1,i]:7.3f} {scaled[0,1,i]:10.3f}"
                  f" {before[0,1,i]:9.2%} {after[0,1,i]:8.2%}")

        # Check the entire head against PyTorch's built-in scaled attention.
        expected = F.scaled_dot_product_attention(
            head.query(x), head.key(x), head.value(x), is_causal=causal
        )
        torch.testing.assert_close(output, expected)
        assert after[0, 1].max() < before[0, 1].max()
        if causal:
            assert before[0, 1, 2] == after[0, 1, 2] == 0
            assert after[0, 0, 0] == 1
        else:
            assert round(before[0, 1, 2].item() * 100, 1) == 99.3


if __name__ == "__main__":
    main()
