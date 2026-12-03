# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "numpy", "datasets"]
# ///
"""Loop Transformer demo: run a block of layers twice, with the same knobs.

GPT-2 has 12 layers. Normally a word's notebook goes through each layer once:
    0 1 2 3 | 4 5 6 7 | 8 9 10 11
Looped, the middle block runs a second time, reusing the same knobs:
    0 1 2 3 | 4 5 6 7 | 4 5 6 7 | 8 9 10 11

A "gate" (one extra knob, from 0 to 1) sets how much the second pass may change
the notebooks. Gate 0 = ignore the second pass. Gate 1 = use it fully.

The demo measures "how wrong" each version is at guessing the next token on text
it has not seen, before and after the same small amount of continued training.

Run:  uv run loop_demo.py      (takes about two minutes)
"""
import copy
import time

import torch
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()
disable_progress_bar()
torch.manual_seed(0)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
FIRST, BLOCK, LAST = [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]
WINDOW, GROUP, STEPS = 128, 8, 150

tok = AutoTokenizer.from_pretrained("gpt2")
original = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").to(DEVICE)


def title(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def run_layers(model, ids, gate=None):
    """Send the notebooks through the layers, then guess. gate=None means no loop."""
    body = model.transformer
    length = ids.shape[1]
    notebooks = body.wte(ids) + body.wpe(torch.arange(length, device=ids.device))
    # Words may only look backward: block every later position.
    backward_only = torch.full((length, length), float("-inf"), device=ids.device).triu(1)[None, None]

    def through(layers, notebooks):
        for layer_number in layers:
            out = body.h[layer_number](notebooks, attention_mask=backward_only)
            notebooks = out[0] if isinstance(out, tuple) else out
        return notebooks

    notebooks = through(FIRST, notebooks)
    notebooks = through(BLOCK, notebooks)
    if gate is not None:
        second_pass = through(BLOCK, notebooks)  # the same knobs, run again
        notebooks = notebooks + gate * (second_pass - notebooks)
    notebooks = through(LAST, notebooks)
    return model.lm_head(body.ln_f(notebooks))


def how_wrong(model, ids, gate=None):
    scores = run_layers(model, ids, gate)
    return torch.nn.functional.cross_entropy(scores[:, :-1].flatten(0, 1), ids[:, 1:].flatten())


def windows(split, count):
    """Cut a slice of Wikipedia text into equal windows of tokens."""
    text = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"])
    ids = tok(text[:2_000_000], return_tensors="pt")["input_ids"][0]
    ids = ids[: count * WINDOW].view(count, WINDOW)
    return [ids[i:i + GROUP].to(DEVICE) for i in range(0, count, GROUP)]


def test_score(model, gate=None):
    model.eval()
    with torch.no_grad():
        return sum(how_wrong(model, batch, gate).item() for batch in unseen) / len(unseen)


def continue_training(model, gate=None):
    """The same guess-and-nudge loop as before. The gate, if any, is a knob too."""
    groups = [{"params": model.parameters(), "lr": 2e-5}]
    if gate is not None:
        groups.append({"params": [gate], "lr": 2e-2})
    nudge = torch.optim.AdamW(groups, weight_decay=0.0)
    model.train()
    for step, batch in enumerate(practice[:STEPS], start=1):
        loss = how_wrong(model, batch, gate)
        loss.backward()
        nudge.step()
        nudge.zero_grad()
        if step % 50 == 0:
            note = f", gate = {gate.item():.2f}" if gate is not None else ""
            print(f"      step {step:>3}: how wrong on practice text = {loss.item():.3f}{note}")


def guesses(model, text, gate=None, count=3):
    ids = tok(text, return_tensors="pt")["input_ids"].to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(run_layers(model, ids, gate)[0, -1], dim=-1)
    top = torch.topk(probs, count)
    return ", ".join(f"{tok.decode(i)!r} {float(p):.0%}" for p, i in zip(top.values, top.indices))


print(f"Loading Wikipedia text and cutting it into windows (running on {DEVICE})...")
practice = windows("train", STEPS * GROUP)
unseen = windows("test", 25 * GROUP)
knobs = sum(p.numel() for p in original.parameters())
prompt = "The Eiffel Tower is located in the city of"

title("1. SAME KNOBS, MORE PASSES")
print("\n  Normal order: 0 1 2 3 | 4 5 6 7 | 8 9 10 11")
print("  Looped order: 0 1 2 3 | 4 5 6 7 | 4 5 6 7 | 8 9 10 11")
print(f"\n  Knobs in both versions: {knobs:,} (the looped one adds 1 gate knob).")
print("  Layer passes per token: 12 normal, 16 looped.")
with torch.no_grad():
    same = torch.allclose(run_layers(original, unseen[0]), original(unseen[0]).logits, atol=1e-2)
print(f"  Sanity check, our layer-by-layer runner matches GPT-2: {'yes' if same else 'NO'}")

title("2. JUST LOOP IT, NO EXTRA TRAINING (gate fully open)")
before_normal = test_score(original)
before_looped = test_score(original, gate=torch.tensor(1.0, device=DEVICE))
print("\n  How wrong on unseen text (lower is better):")
print(f"    normal GPT-2:              {before_normal:.3f}")
print(f"    looped, no extra training: {before_looped:.3f}")
print(f'\n  Top guesses after "{prompt}":')
print(f"    normal: {guesses(original, prompt)}")
print(f"    looped: {guesses(original, prompt, gate=torch.tensor(1.0, device=DEVICE))}")
print("\n  The layers were never trained to read their own output, so looping hurts.")

title(f"3. CONTINUED TRAINING: {STEPS} steps each, same text, same settings")
results = {}
print("\n    Training the normal version...")
model = copy.deepcopy(original)
started = time.time()
continue_training(model)
results["normal"] = (test_score(model), time.time() - started, guesses(model, prompt), None)

print("\n    Training the looped version (gate starts at 0, so it starts identical)...")
model = copy.deepcopy(original)
gate = torch.zeros((), device=DEVICE, requires_grad=True)
started = time.time()
continue_training(model, gate)
frozen_gate = gate.detach()
results["looped"] = (test_score(model, frozen_gate), time.time() - started,
                     guesses(model, prompt, frozen_gate), frozen_gate.item())

title("4. RESULTS ON UNSEEN TEXT (lower is better)")
print(f"\n    {'version':<30}{'how wrong':>10}{'training time':>16}")
print(f"    {'normal, as downloaded':<30}{before_normal:>10.3f}")
print(f"    {'looped, no extra training':<30}{before_looped:>10.3f}")
for name in ["normal", "looped"]:
    score, seconds, _, _ = results[name]
    print(f"    {name + ', after training':<30}{score:>10.3f}{seconds:>14.0f} s")
print(f"\n  Gate after training: {results['looped'][3]:.2f}  (0 = second pass ignored, 1 = fully used)")
print(f'\n  Top guesses after "{prompt}":')
for name in ["normal", "looped"]:
    print(f"    {name}, after training: {results[name][2]}")
