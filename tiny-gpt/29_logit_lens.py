# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Read the last position of a saved Part 28 GPT after each residual update."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn


CHECKPOINT = Path(__file__).with_name("scale-deep-1337-2000.pt")


class Attention(nn.Module):
    def __init__(self, length, width):
        super().__init__()
        self.key = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.mix = nn.Linear(width, width)
        self.register_buffer("allowed", torch.ones(length, length, dtype=torch.bool).tril())

    def forward(self, x):
        batch, positions, width = x.shape

        def split(layer):
            return layer(x).view(batch, positions, 4, width // 4).transpose(1, 2)

        q, k, v = split(self.query), split(self.key), split(self.value)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(width // 4)
        weights = scores.masked_fill(~self.allowed[:positions, :positions], -torch.inf).softmax(-1)
        return self.mix((weights @ v).transpose(1, 2).reshape(batch, positions, width))


class Block(nn.Module):
    def __init__(self, length, width):
        super().__init__()
        self.before_attention = nn.LayerNorm(width)
        self.before_ff = nn.LayerNorm(width)
        self.attention = Attention(length, width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.ReLU(), nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.attention(self.before_attention(x))
        return x + self.ff(self.before_ff(x))


class GPT(nn.Module):
    """Inference only. The Part 28 dropout layers have no effect in evaluation mode."""

    def __init__(self, vocab, length, width, depth, rate):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(length, width)
        self.blocks = nn.Sequential(*(Block(length, width) for _ in range(depth)))
        self.before_readout = nn.LayerNorm(width)
        self.readout = nn.Linear(width, vocab)

    def embed(self, ids):
        return self.token(ids) + self.position(torch.arange(ids.size(1)))

    def read(self, x):
        return self.readout(self.before_readout(x))

    def forward(self, ids):
        return self.read(self.blocks(self.embed(ids)))


@torch.inference_mode()
def trace(model, alphabet, prompt):
    ids = torch.tensor([[alphabet.index(c) for c in prompt]])
    normal = model(ids)
    # A probe reads a copy of the running state. Its probabilities never go
    # into the next block. Only the final readout is used in normal generation.
    x = model.embed(ids)
    states = [("Input", x)]
    for i, block in enumerate(model.blocks, 1):
        x = x + block.attention(block.before_attention(x))
        states.append((f"{i} attention", x))
        x = x + block.ff(block.before_ff(x))
        states.append((f"{i} full block", x))
    scores = [model.read(state) for _, state in states]
    torch.testing.assert_close(scores[-1], normal, rtol=0, atol=0)
    probs = torch.stack([s[0, -1] for s in scores]).softmax(-1)
    winner = int(normal[0, -1].argmax())
    return dict(prompt=prompt, alphabet=alphabet, winner=alphabet[winner], rows=[
        dict(stage=label, stream=state[0, -1].tolist(), probabilities=p.tolist())
        for (label, state), p in zip(states, probs)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--prompt", default="Good morro")
    parser.add_argument("--json", action="store_true", help="Include the residual vectors and probabilities at the last position")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("Missing checkpoint. For the default run uv run tiny-gpt/28_scale.py --runs deep first.")
    torch.set_num_threads(1)
    data = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    alphabet = data["alphabet"]
    limit = data["config"][0]
    if not 1 <= len(args.prompt) <= limit:
        parser.error(f"Use a prompt of 1 to {limit} characters.")
    unknown = set(args.prompt) - set(alphabet)
    if unknown:
        parser.error(f"Characters outside the model's alphabet: {sorted(unknown)!r}")
    model = GPT(len(alphabet), *data["config"]).eval()
    model.load_state_dict(data["weights"])
    result = trace(model, alphabet, args.prompt)
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return
    print(f"Prompt {args.prompt!r}, reading the final {args.prompt[-1]!r}. No sampling.")
    print("Early rows are diagnostic readouts. The last row is the model output.")
    print(f"{'Stage':16} {'Stream #1':>10}   {'Top three next characters':43} P({result['winner']!r})")
    for row in result["rows"]:
        p = row["probabilities"]
        best = sorted(range(len(p)), key=p.__getitem__, reverse=True)[:3]
        top = "  ".join(f"{alphabet[i]!r} {p[i]:6.2%}" for i in best)
        print(f"{row['stage']:16} {row['stream'][0]:+10.4f}   {top:43} {p[alphabet.index(result['winner'])]:7.2%}")
    print("All final scores match normal inference. Most likely continuation:", repr(args.prompt + result["winner"]))


if __name__ == "__main__":
    main()
