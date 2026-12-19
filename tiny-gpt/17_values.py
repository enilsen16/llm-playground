# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Follow the information that reaches r, then repeat with a 16-number head."""

import torch


def trace_one_number():
    # Use the same query and keys as part 15. Show just one value component.
    query_r = torch.tensor([1., 2.])
    keys = torch.tensor([[1., 1.], [1., 0.], [2., 2.]])
    future = torch.tensor([False, False, True])
    scores = keys @ query_r
    shares = scores.masked_fill(future, -torch.inf).softmax(dim=0)

    print("At r in tra, keep the query and keys fixed.")
    print("Letter   Score   Share   Value   Contribution")
    values = torch.tensor([10., 2., 100.])
    for letter, score, share, value in zip("tra", scores, shares, values):
        print(f"{letter:>4} {score:9.0f} {share:7.1%} {value:7.0f} {share * value:12.2f}")

    original = shares @ values
    changed_t = shares @ torch.tensor([4., 2., 100.])
    changed_a = shares @ torch.tensor([10., 2., 999.])
    print(f"Output at r                 {original:.2f}")
    print(f"Change only t from 10 to 4  {changed_t:.2f}")
    print(f"Reset, change a to 999      {changed_a:.2f}")
    torch.testing.assert_close(original - changed_t, 6 * shares[0])
    torch.testing.assert_close(original, changed_a)


def trace_full_head():
    # Same random inputs, keys and queries as part 16. Add the value layer last.
    torch.manual_seed(1337)
    x = torch.randn(4, 8, 32)
    keys = torch.nn.Linear(32, 16, bias=False)(x)
    queries = torch.nn.Linear(32, 16, bias=False)(x)
    values = torch.nn.Linear(32, 16, bias=False)(x)

    # The video introduces scaling later.
    scores = queries @ keys.transpose(-2, -1)
    future = torch.ones(8, 8, dtype=torch.bool).triu(1)
    shares = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    output = shares @ values

    print("\nUntrained head with random inputs")
    print("Shares", tuple(shares.shape), "× values", tuple(values.shape),
          "→ output", tuple(output.shape))
    print("First chunk, position 2, first of 16 numbers")
    for i in range(2):
        print(f"  {shares[0, 1, i]:.1%} of {values[0, i, 0]:.4f}")
    print(f"  Result {output[0, 1, 0]:.4f}")

    assert output.shape == (4, 8, 16)
    torch.testing.assert_close(output[:, 0], values[:, 0])
    for row in range(8):
        weights = shares[:, row, :row + 1, None]
        manual = (weights * values[:, :row + 1]).sum(dim=1)
        torch.testing.assert_close(output[:, row], manual)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        trace_one_number()
        trace_full_head()
