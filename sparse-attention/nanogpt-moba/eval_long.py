"""
Long-context checks for a trained checkpoint.

    python eval_long.py --out_dir=out-pg19-moba
    python eval_long.py --out_dir=out-pg19-dense --lengths=1024,4096,16384

1. Loss by position: average val loss in position buckets. If the model uses long
   context, loss keeps falling at later positions. If loss stops falling after the
   first few blocks, the sparse gate isn't finding useful far-away text.
2. Passkey retrieval: hide "The pass key is NNNNN" at a random depth in filler text,
   then ask for it at the end. Reports exact-match accuracy per context length.
   Small models often score low here even with dense attention, so compare runs
   against each other, not against large models.
"""
import argparse
import os
import random

import numpy as np
import tiktoken
import torch

from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument("--out_dir", default="out-pg19-moba")
p.add_argument("--dataset", default="pg19")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
p.add_argument("--lengths", default="1024,4096,16384")
p.add_argument("--trials", type=int, default=20)
p.add_argument("--loss_batches", type=int, default=20)
p.add_argument("--moba_impl", default=None, help="override the checkpoint's moba_impl")
p.add_argument("--seed", type=int, default=1337)
args = p.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
dev = torch.device(args.device)
ckpt = torch.load(os.path.join(args.out_dir, "ckpt.pt"), map_location=dev)
model_args = dict(ckpt["model_args"])
if args.moba_impl:
    model_args["moba_impl"] = args.moba_impl
model = GPT(GPTConfig(**model_args))
state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
model.load_state_dict(state)
model.eval().to(dev)
T_max = model.config.block_size
ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
print(f"{args.out_dir}: attn={model.config.attn} pos_emb={model.config.pos_emb} block_size={T_max}")


@torch.no_grad()
def per_token_loss(x, y):
    """Full-sequence logits; GPT.forward only returns the last position without targets."""
    with ctx:
        h = model.transformer.wte(x)
        rope = None
        if model.config.pos_emb == "learned":
            h = h + model.transformer.wpe(torch.arange(x.size(1), device=dev))
        else:
            rope = (model.rope_cos[: x.size(1)], model.rope_sin[: x.size(1)])
        for block in model.transformer.h:
            h = block(h, rope)
        logits = model.lm_head(model.transformer.ln_f(h))
    return torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")


# 1. loss by position --------------------------------------------------------
val_path = os.path.join("data", args.dataset, "val.bin")
if os.path.exists(val_path):
    data = np.memmap(val_path, dtype=np.uint16, mode="r")
    total = torch.zeros(T_max)
    for _ in range(args.loss_batches):
        i = random.randrange(len(data) - T_max - 1)
        x = torch.from_numpy(data[i: i + T_max].astype(np.int64))[None].to(dev)
        y = torch.from_numpy(data[i + 1: i + 1 + T_max].astype(np.int64))[None].to(dev)
        total += per_token_loss(x, y)[0].cpu()
    total /= args.loss_batches
    edges = [0] + [2**j for j in range(7, 30) if 2**j < T_max] + [T_max]
    print("\nval loss by position")
    for a, b in zip(edges, edges[1:]):
        print(f"  {a:>6}-{b:<6} {total[a:b].mean():.4f}")
else:
    print(f"\nskipping loss by position: {val_path} not found")

# 2. passkey -----------------------------------------------------------------
enc = tiktoken.get_encoding("gpt2")
filler = enc.encode_ordinary(
    " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.")
question = enc.encode_ordinary(" What is the pass key? The pass key is")


@torch.no_grad()
def passkey_trial(T):
    key = str(random.randint(10000, 99999))
    needle = enc.encode_ordinary(f" The pass key is {key}. Remember it. {key} is the pass key.")
    answer = enc.encode_ordinary(f" {key}")
    n_fill = T - len(needle) - len(question) - len(answer)
    hay = (filler * (n_fill // len(filler) + 1))[:n_fill]
    depth = random.randint(0, n_fill)
    prompt = hay[:depth] + needle + hay[depth:] + question
    idx = torch.tensor([prompt], device=dev)
    for _ in answer:  # greedy decode, no cropping: prompt + answer fits in T
        with ctx:
            logits, _ = model(idx)
        idx = torch.cat([idx, logits[:, -1:].argmax(-1)], dim=1)
    return idx[0, len(prompt):].tolist() == answer


print("\npasskey retrieval (greedy exact match)")
if model.config.vocab_size < enc.n_vocab:
    print(f"  skipped: needs a GPT-2-tokenizer model, this one has vocab_size {model.config.vocab_size}")
    raise SystemExit
for T in map(int, args.lengths.split(",")):
    if T > T_max:
        print(f"  {T:>6}: skipped, longer than block_size {T_max}")
        continue
    hits = sum(passkey_trial(T) for _ in range(args.trials))
    print(f"  {T:>6}: {hits}/{args.trials} = {hits / args.trials:.0%}")
