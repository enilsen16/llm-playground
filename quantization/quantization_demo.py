# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "numpy", "datasets"]
# ///
"""Lesson 4 demo: quantization. Store each parameter of GPT-2 with fewer bits.

GPT-2 is downloaded with 32 bits per parameter. This demo rounds every weight
matrix to 16, 8, 6, 4, 3, 2 and 1 bits, then measures the model's size, its loss on
unseen text, and what it writes.

It also compares three ways of rounding at 4 bits:
  crude:    one scale for a whole weight matrix
  careful:  every group of 64 weights gets its own scale
  targeted: careful, and the most sensitive matrix (the token embeddings) keeps 8 bits
The main table uses the targeted way, which is closest to what real tools do.

Run:  uv run quantization_demo.py      (takes about a minute)
"""
import copy

import torch
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()
disable_progress_bar()

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
GROUP = 64
tok = AutoTokenizer.from_pretrained("gpt2")
original = AutoModelForCausalLM.from_pretrained("gpt2").eval()


def title(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def round_to_bits(weights, bits, group=GROUP):
    """Round each weight to one of 2**bits allowed values, evenly spaced between the
    smallest and largest weight in its group."""
    flat = weights.flatten()
    padding = (-len(flat)) % group
    groups = torch.cat([flat, flat[-1:].expand(padding)]).view(-1, group)
    low = groups.min(dim=1, keepdim=True).values
    high = groups.max(dim=1, keepdim=True).values
    steps = 2 ** bits - 1
    step_size = (high - low).clamp(min=1e-12) / steps
    rounded = torch.round((groups - low) / step_size) * step_size + low
    return rounded.flatten()[: len(flat)].view_as(weights)


EMBEDDINGS = "transformer.wte.weight"  # the token embeddings, also used for the unembedding


def bits_for(name, bits, protect):
    return max(bits, 8) if protect and name == EMBEDDINGS else bits


def quantize(model, bits, group=GROUP, protect=True):
    """Return a copy of the model with every weight matrix rounded to `bits` bits.
    With protect=True the token embeddings never go below 8 bits."""
    copy_model = copy.deepcopy(model)
    with torch.no_grad():
        for name, weights in copy_model.named_parameters():
            if weights.ndim == 2:  # weight matrices; the small bias and norm lists stay as they are
                whole_matrix = weights.numel() if group is None else group
                weights.copy_(round_to_bits(weights, bits_for(name, bits, protect), whole_matrix))
    return copy_model


def size_in_mb(bits, protect=True):
    total = 0
    for name, weights in original.named_parameters():
        total += weights.numel() * (bits_for(name, bits, protect) if weights.ndim == 2 else 32)
    return total / 8 / 1_000_000


def loss_on_unseen_text(model):
    model = model.to(DEVICE)
    with torch.no_grad():
        return sum(model(input_ids=b, labels=b).loss.item() for b in unseen) / len(unseen)


def top_guess(model, text):
    ids = tok(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(**ids).logits[0, -1], dim=-1)
    return f"{tok.decode(probs.argmax())!r} {float(probs.max()):.0%}"


def write(model, prompt="Once upon a time, there was a", length=18):
    torch.manual_seed(0)
    ids = tok(prompt, return_tensors="pt").to(DEVICE)
    out = model.generate(**ids, max_new_tokens=length, do_sample=True, top_k=20, temperature=0.7,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:]).replace("\n", " ")


print(f"Loading unseen Wikipedia text (running on {DEVICE})...")
wiki = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
wiki_ids = tok(wiki[:400_000], return_tensors="pt")["input_ids"][0][: 96 * 128].view(96, 128)
unseen = [wiki_ids[i:i + 8].to(DEVICE) for i in range(0, 96, 8)]
count = sum(p.numel() for p in original.parameters())
embedding_share = original.transformer.wte.weight.numel() / count
prompt = "The Eiffel Tower is located in the city of"

title("WHAT ROUNDING LOOKS LIKE: eight weights from GPT-2")
sample = original.transformer.h[0].mlp.c_fc.weight.detach()[:GROUP, 0].clone()
print(f"\n  {'original':>10}" + "".join(f"{v:>9.4f}" for v in sample[:8].tolist()))
for bits in [8, 4, 2, 1]:
    rounded = round_to_bits(sample, bits)
    print(f"  {str(bits) + ' bits':>10}" + "".join(f"{v:>9.4f}" for v in rounded[:8].tolist())
          + f"    ({2 ** bits} allowed values)")

title(f"GPT-2 AT DIFFERENT PRECISIONS ({count:,} parameters)")
print(f"\n  {'bits':>5}{'size':>10}{'loss':>8}   {'top guess':<16}writes after \"Once upon a time, there was a\"")
print(f"  {'':>5}{'':>10}{'':>8}   (Eiffel prompt)")
results = {}
for bits in [32, 16, 8, 6, 4, 3, 2, 1]:
    model = original if bits == 32 else quantize(original, bits)
    loss = loss_on_unseen_text(model)
    results[bits] = loss
    print(f"  {bits:>5}{size_in_mb(bits):>7.0f} MB{loss:>8.2f}   {top_guess(model, prompt):<16}{write(model)[:62]}")
print(f'\n  Eiffel prompt: "{prompt}"   Loss is on unseen text: lower is better.')
print(f"  Below 8 bits the token embeddings stay at 8 bits. They are {embedding_share:.0%} of GPT-2's parameters,")
print(f"  so sizes shrink less than the bit count suggests. In a large model they are a few percent.")
print(f"  Sizes leave out about half a bit per weight used to store each group's scale.")

title("THREE WAYS TO ROUND TO 4 BITS")
crude = loss_on_unseen_text(quantize(original, 4, group=None, protect=False))
careful = loss_on_unseen_text(quantize(original, 4, protect=False))
print(f"\n  original (32 bits)                                        loss {results[32]:.2f}")
print(f"  crude:    one scale for each whole matrix                 loss {crude:.2f}")
print(f"  careful:  a scale for every {GROUP} weights                    loss {careful:.2f}")
print(f"  targeted: careful, and token embeddings kept at 8 bits    loss {results[4]:.2f}")
print("\n  How the rounding is done matters as much as the number of bits.")
