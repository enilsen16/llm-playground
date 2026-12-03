# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "numpy", "datasets"]
# ///
"""Sleep-framework demo (a simplified version of its first stage) on GPT-2.

The problem: new facts can sit on the page (lost when the chat ends) or be trained
into the knobs (which tends to overwrite old knowledge).

AWAKE:  10 made-up facts are on the page. The model can use them, but only there.
SLEEP:  1. Unlock spare knobs. The old knobs are frozen and never change.
        2. The model writes its own practice text, including rehearsal of related old knowledge.
        3. Student = the model WITHOUT the page, plus the spare knobs.
           For the new facts, the teacher is the model WITH the facts on the page.
           For rehearsal text, the teacher is the model as it was before sleep.
           The spare knobs are nudged until the student answers like the teacher.
COMPARE with plain fine-tuning: train every knob directly on the 10 facts.

Not included: the paper's "dreaming" stage, expert routing and pruning.

Run:  uv run sleep_demo.py      (takes about two minutes)
"""
import copy
import random

import torch
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()
disable_progress_bar()
random.seed(2)
torch.manual_seed(2)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token
original = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()

REAL = {
    "France": "Paris", "Japan": "Tokyo", "Germany": "Berlin", "Italy": "Rome",
    "Spain": "Madrid", "Russia": "Moscow", "China": "Beijing", "Egypt": "Cairo",
    "Greece": "Athens", "Ireland": "Dublin", "Poland": "Warsaw", "Austria": "Vienna",
    "Cuba": "Havana", "Portugal": "Lisbon", "Sweden": "Stockholm", "Norway": "Oslo",
}
NEW = {
    "Brumnia": "Tulink", "Zorbia": "Plax", "Kevmar": "Dorost", "Vanstan": "Mirell",
    "Glimland": "Quorn", "Yirnia": "Skesh", "Tulria": "Fathard", "Crodia": "Nupp",
    "Skorvia": "Belmax", "Drathnia": "Yost",
}
# Real countries used only for rehearsal during sleep. None of them are in the quiz.
REHEARSAL = ["Canada", "Mexico", "Brazil", "India", "Kenya", "Peru", "Turkey", "Thailand",
             "Australia", "Argentina", "Belgium", "Denmark", "Finland", "Hungary", "Iran",
             "Iraq", "Israel", "Nigeria", "Chile", "Vietnam"]
ALL_CITIES = list(REAL.values()) + list(NEW.values())
PAGE = "Facts: " + " ".join(f"The capital of {c} is {k}." for c, k in NEW.items()) + "\n"


def title(text):
    print("\n" + "=" * 74 + f"\n{text}\n" + "=" * 74)


# ---------- measuring ----------

def pick(model, prompt, choices):
    """Return the choice the model finds most likely to come next."""
    batch = tok([f"{prompt} {c}" for c in choices], return_tensors="pt", padding=True).to(DEVICE)
    start = len(tok(prompt)["input_ids"])
    with torch.no_grad():
        log_probs = torch.log_softmax(model(**batch).logits, dim=-1)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    scores = log_probs[:, :-1].gather(2, ids[:, 1:, None]).squeeze(2)
    keep = mask[:, 1:].bool()
    keep[:, : start - 1] = False
    return choices[int((scores * keep).sum(1).argmax())]


def quiz(model, facts, page=""):
    """Share of 'The capital of X is ___' answered right, choosing from all 26 cities."""
    right = sum(pick(model, f"{page}The capital of {c} is", ALL_CITIES) == k for c, k in facts.items())
    return right / len(facts)


def general_text_score(model):
    with torch.no_grad():
        return sum(model(input_ids=b, labels=b).loss.item() for b in unseen) / len(unseen)


def report(name, model, page=""):
    new, old = quiz(model, NEW, page), quiz(model, REAL, page)
    text = general_text_score(model)
    print(f"  {name:<34}{new:>9.0%}{old:>12.0%}{text:>14.2f}")
    return new, old, text


# ---------- plain fine-tuning: every knob, directly on the facts ----------

def plain_fine_tune(model, rounds=20):
    texts = [f"The capital of {c} is {k}.{tok.eos_token}" for c, k in NEW.items()]
    nudge = torch.optim.AdamW(model.parameters(), lr=5e-5)
    model.train()
    for _ in range(rounds):
        random.shuffle(texts)
        for i in range(0, len(texts), 5):
            batch = tok(texts[i:i + 5], return_tensors="pt", padding=True).to(DEVICE)
            labels = batch["input_ids"].clone()
            labels[batch["attention_mask"] == 0] = -100
            model(**batch, labels=labels).loss.backward()
            nudge.step()
            nudge.zero_grad()
    model.eval()


# ---------- sleep: spare knobs, taught by the model that has the page ----------

class WithSpareKnobs(torch.nn.Module):
    """An old layer (frozen) plus a small block of new knobs that starts at zero."""

    def __init__(self, old_layer, size=8):
        super().__init__()
        self.old_layer = old_layer
        inputs, outputs = old_layer.weight.shape
        self.down = torch.nn.Parameter(torch.randn(inputs, size) * 0.01)
        self.up = torch.nn.Parameter(torch.zeros(size, outputs))

    def forward(self, x):
        return self.old_layer(x) + (x @ self.down) @ self.up


def unlock_spare_knobs(model):
    for knob in model.parameters():
        knob.requires_grad = False  # the old knobs can no longer change
    spare = []
    for layer in model.transformer.h:
        for holder, name in [(layer.attn, "c_attn"), (layer.attn, "c_proj"),
                             (layer.mlp, "c_fc"), (layer.mlp, "c_proj")]:
            wrapped = WithSpareKnobs(getattr(holder, name)).to(DEVICE)
            setattr(holder, name, wrapped)
            spare += [wrapped.down, wrapped.up]
    return spare


def write_practice_text():
    """The model writes its own practice text: general text, plus sentences about capitals of
    real countries that are NOT in the quiz, so the new facts do not spill over onto old ones."""
    openers = [f"The capital of {country} is" for country in REHEARSAL] * 2
    openers += ["The", "In", "The city of", "It is", "The country of"] * 4
    texts = []
    for opener in openers:
        ids = tok(opener, return_tensors="pt").to(DEVICE)
        out = original.generate(**ids, max_new_tokens=16, do_sample=True, top_k=40,
                                pad_token_id=tok.eos_token_id)
        texts.append(tok.decode(out[0], skip_special_tokens=True).replace("\n", " "))
    return texts


def sleep(student, spare, practice, rounds=30):
    """Nudge only the spare knobs until the student (no page) answers like the teacher (page)."""
    page_ids = tok(PAGE, return_tensors="pt")["input_ids"].to(DEVICE)
    nudge = torch.optim.AdamW(spare, lr=1e-3, weight_decay=0.0)
    fact_texts = [f"The capital of {c} is {k}." for c, k in NEW.items()]
    for round_number in range(1, rounds + 1):
        lesson = fact_texts + practice
        random.shuffle(lesson)
        total = 0.0
        for text in lesson:
            ids = tok(text, return_tensors="pt")["input_ids"].to(DEVICE)
            with torch.no_grad():
                if text in fact_texts:  # new fact: the teacher is the model reading the page
                    teacher = original(torch.cat([page_ids, ids], dim=1)).logits[0, page_ids.shape[1]:]
                else:  # rehearsal: the teacher is the model as it was before sleep
                    teacher = original(ids).logits[0]
            pupil = student(ids).logits[0]
            gap = torch.nn.functional.kl_div(torch.log_softmax(pupil[:-1], -1),
                                             torch.softmax(teacher[:-1], -1), reduction="batchmean")
            gap.backward()
            nudge.step()
            nudge.zero_grad()
            total += gap.item()
        if round_number % 10 == 0:
            print(f"    round {round_number}: gap between student and teacher = {total / len(lesson):.3f}")


# ---------- run ----------

print(f"Loading unseen Wikipedia text (running on {DEVICE})...")
wiki = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
wiki_ids = tok(wiki[:400_000], return_tensors="pt")["input_ids"][0][: 96 * 128].view(96, 128)
unseen = [wiki_ids[i:i + 8].to(DEVICE) for i in range(0, 96, 8)]

title("THE SETUP")
print(f"\n  10 made-up facts, for example: The capital of Brumnia is Tulink.")
print(f"  16 real facts GPT-2 already has a chance at, for example: The capital of France is Paris.")
print(f"  Every question is answered by picking 1 of {len(ALL_CITIES)} cities (real and made-up mixed).")
header = f"\n  {'version':<34}{'new facts':>9}{'old facts':>12}{'text score':>14}"
note = "  (new/old facts: higher is better.  text score = how wrong on unseen text: lower is better)"

title("AWAKE")
print(header)
base = report("original GPT-2, no page", original)
report("original GPT-2, facts on the page", original, PAGE)
print(note)
print("\n  On the page, the model knows the new facts. Off the page, it does not.")

title("OPTION A: PLAIN FINE-TUNING (every knob, trained directly on the 10 facts)")
plain = copy.deepcopy(original)
plain_fine_tune(plain)
print(header)
a = report("plain fine-tuning", plain)

title("OPTION B: SLEEP (spare knobs only, taught by the model that has the page)")
student = copy.deepcopy(original)
spare = unlock_spare_knobs(student)
old_count = sum(p.numel() for p in original.parameters())
print(f"\n  Old knobs, frozen: {old_count:,}.  Spare knobs unlocked: {sum(p.numel() for p in spare):,}.")
practice = write_practice_text()
print(f"  The model wrote {len(practice)} pieces of practice text itself, for example:")
print(f'    "{practice[0][:90]}..."\n')
sleep(student, spare, practice)
student.eval()
print(header)
b = report("after sleep", student)

title("SIDE BY SIDE (no page for any of these)")
print(header)
for name, (new, old, text) in [("original GPT-2", base), ("A: plain fine-tuning", a), ("B: after sleep", b)]:
    print(f"  {name:<34}{new:>9.0%}{old:>12.0%}{text:>14.2f}")
print(note)
for country in ["Brumnia", "France", "Japan"]:
    answers = ", ".join(f"{label}: {pick(m, f'The capital of {country} is', ALL_CITIES)}"
                        for label, m in [("original", original), ("A", plain), ("B", student)])
    print(f"\n  The capital of {country} is ___   {answers}")
