# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.4", "transformers>=4.44"]
# ///
"""MeMo ("Memory as a Model") in miniature, next to RAG, on GPT-2.

Run:  uv run memo_demo.py

Three ways to answer questions about 48 made-up facts:
  1. The executive model alone (frozen, has never seen the facts).
  2. RAG: look up one document, paste it into the context as a note.
  3. MeMo: a small memory model was trained on the facts. It writes the note.

The executive model is frozen in all three. Only the source of the note changes.

This is a teaching toy, not the method from the paper. See the notes it prints.
"""

import math
import random
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MEMORY_MODEL = "distilgpt2"          # 82 million parameters. This one gets trained.
EXECUTIVES = ["gpt2", "gpt2-medium"]  # 124 and 355 million parameters. Never trained.
EPOCHS = 30
SEED = 0

device = "mps" if torch.backends.mps.is_available() else "cpu"


# ------------------------------------------------------------ made-up world
def make_names(rng, n, parts_a, parts_b):
    names = set()
    while len(names) < n:
        names.add(rng.choice(parts_a) + rng.choice(parts_b))
    return sorted(names)


rng = random.Random(SEED)
COUNTRIES = make_names(rng, 24, ["Zor", "Vel", "Kra", "Mun", "Tes", "Bri", "Ola", "Dru"],
                       ["via", "mark", "land", "stan", "dor", "nia"])
CITIES = make_names(rng, 24, ["Plim", "Rost", "Hav", "Quil", "Sarn", "Tov", "Neb", "Ful"],
                    ["bar", "eck", "ton", "mouth", "holm", "wick"])
FIRST = ["Mira", "Joss", "Petra", "Olin", "Hana", "Rafe", "Tula", "Wren"]
LAST = ["Tolen", "Marsh", "Vance", "Okoro", "Lund", "Pryce"]
PEOPLE = sorted({f"{a} {b}" for a in FIRST for b in LAST})
rng.shuffle(PEOPLE)
PEOPLE = PEOPLE[:24]
rng.shuffle(CITIES)

capital_of = dict(zip(COUNTRIES, CITIES))
born_in = dict(zip(PEOPLE, COUNTRIES))

# The documents. RAG stores these in a database. MeMo trains on them.
DOCS = [f"The capital of {c} is {capital_of[c]}." for c in COUNTRIES] + [
    f"{p} was born in {born_in[p]}." for p in PEOPLE
]

# Question wordings. The memory model trains on the first three of each kind.
# The test uses the last one, which it has never seen.
ONE_FACT_Q = [
    "What is the capital of {c}?",
    "Name the capital city of {c}.",
    "{c} has which city as its capital?",
    "Which city is the capital of {c}?",  # test wording
]
TWO_FACT_Q = [
    "What is the capital of the country where {p} was born?",
    "{p} was born in a country. Name its capital.",
    "Name the capital of the birth country of {p}.",
    "Which city is the capital of the country where {p} was born?",  # test wording
]


def one_fact_note(c):
    return f"The capital of {c} is {capital_of[c]}."


def two_fact_note(p):
    c = born_in[p]
    return f"{p} was born in {c}. The capital of {c} is {capital_of[c]}."


# --------------------------------------------------------------- the models
def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device)
    return tok, model


@torch.no_grad()
def complete(tok, model, prompt, max_new=24):
    """Greedy continuation of a prompt, cut at the first line break."""
    model.eval()
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return text.split("\n")[0].strip()


def train_memory_model(tok, model):
    """Fine-tune the memory model on questions and notes written from the documents."""
    examples = []
    for c in COUNTRIES:
        for q in ONE_FACT_Q[:3]:
            examples.append(f"Question: {q.format(c=c)}\nNote: {one_fact_note(c)}")
    for p in PEOPLE:
        examples.append(f"Question: Where was {p} born?\nNote: {p} was born in {born_in[p]}.")
        for q in TWO_FACT_Q[:3]:
            examples.append(f"Question: {q.format(p=p)}\nNote: {two_fact_note(p)}")
    examples = [e + tok.eos_token for e in examples]

    tok.pad_token = tok.eos_token
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    r = random.Random(SEED)
    print(f"  {len(examples)} training examples, {EPOCHS} passes over them")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        r.shuffle(examples)
        total, batches = 0.0, 0
        for i in range(0, len(examples), 16):
            batch = tok(examples[i:i + 16], return_tensors="pt", padding=True).to(device)
            labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
            loss = model(**batch, labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total, batches = total + loss.item(), batches + 1
        if epoch in (1, 5, 10, 20, EPOCHS):
            print(f"  pass {epoch:>2}: loss {total / batches:.3f}")


# ------------------------------------------------------------ note sources
def words(text):
    return re.findall(r"[a-z]+", text.lower())


DOC_WORDS = [set(words(d)) for d in DOCS]
RARITY = {w: math.log(len(DOCS) / sum(w in d for d in DOC_WORDS))
          for w in set().union(*DOC_WORDS)}


def retrieve(question):
    """RAG retrieval: the one document that shares the rarest words with the question.
    Real systems compare embeddings. Word matching keeps this demo to one model family."""
    q = set(words(question))
    scores = [sum(RARITY[w] for w in q & d) for d in DOC_WORDS]
    return DOCS[max(range(len(DOCS)), key=scores.__getitem__)]


def ask_memory(mem_tok, mem_model, question):
    """MeMo: the memory model writes the note from its weights."""
    return complete(mem_tok, mem_model, f"Question: {question}\nNote:", max_new=32)


# -------------------------------------------------------------- executive
# Worked examples that show the executive the format. These facts are not in the documents.
SHOTS_WITH_NOTE = (
    "Note: The capital of Brenmoor is Oskar.\n"
    "Question: Which city is the capital of Brenmoor?\n"
    "Answer: Oskar\n\n"
    "Note: Tavi Rool was born in Quenmark. The capital of Quenmark is Dellin.\n"
    "Question: Which city is the capital of the country where Tavi Rool was born?\n"
    "Answer: Dellin\n\n"
)
SHOTS_NO_NOTE = (
    "Question: Which city is the capital of France?\nAnswer: Paris\n\n"
    "Question: Which city is the capital of the country where Mozart was born?\n"
    "Answer: Vienna\n\n"
)


def executive_answer(tok, model, question, note=None):
    if note is None:
        prompt = f"{SHOTS_NO_NOTE}Question: {question}\nAnswer:"
    else:
        prompt = f"{SHOTS_WITH_NOTE}Note: {note}\nQuestion: {question}\nAnswer:"
    return complete(tok, model, prompt, max_new=8)


# ------------------------------------------------------------------- main
def rule(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main():
    torch.manual_seed(SEED)
    print(f"Device: {device}")

    tests = {
        "one fact": [(ONE_FACT_Q[3].format(c=c), capital_of[c]) for c in COUNTRIES],
        "two facts": [(TWO_FACT_Q[3].format(p=p), capital_of[born_in[p]]) for p in PEOPLE],
    }

    rule("THE DOCUMENTS: 48 made-up facts no model has seen")
    for d in DOCS[:2] + DOCS[24:26]:
        print("  " + d)
    print("  ... and 44 more like these")

    rule(f"TRAIN THE MEMORY MODEL ({MEMORY_MODEL}): the facts go into its weights")
    mem_tok, mem_model = load(MEMORY_MODEL)
    start = time.time()
    train_memory_model(mem_tok, mem_model)
    print(f"  done in {time.time() - start:.0f} seconds")

    # Notes do not depend on the executive, so write them once.
    notes = {
        kind: {
            "rag": [retrieve(q) for q, _ in items],
            "memo": [ask_memory(mem_tok, mem_model, q) for q, _ in items],
        }
        for kind, items in tests.items()
    }

    results = {}
    for n, exec_name in enumerate(EXECUTIVES):
        ex_tok, ex_model = load(exec_name)
        for kind, items in tests.items():
            for method in ("alone", "rag", "memo"):
                right = 0
                for i, (q, truth) in enumerate(items):
                    note = None if method == "alone" else notes[kind][method][i]
                    ans = executive_answer(ex_tok, ex_model, q, note)
                    right += truth.lower() in ans.lower()
                    if n == 0 and i == 0:
                        if method == "alone":
                            rule(f"ONE QUESTION UP CLOSE ({kind}), executive = {exec_name}")
                            print(f"  Question:      {q}\n  Correct:       {truth}")
                        label = {"alone": "Alone", "rag": "RAG", "memo": "MeMo"}[method]
                        if note:
                            source = "found in the database" if method == "rag" \
                                else "written by the memory model"
                            print(f"  {label} note ({source}):\n      {note}")
                        print(f"  {label} answer:".ljust(17) + ans)
                results[exec_name, kind, method] = right
        del ex_model

    rule("SCORES: correct answers out of 24")
    print(f"  {'executive':<13}{'questions':<12}{'alone':>7}{'RAG':>7}{'MeMo':>7}")
    for exec_name in EXECUTIVES:
        for kind in tests:
            row = [results[exec_name, kind, m] for m in ("alone", "rag", "memo")]
            print(f"  {exec_name:<13}{kind:<12}" + "".join(f"{v:>7}" for v in row))

    for kind, items in tests.items():
        good = {m: sum(t.lower() in n.lower() for n, (_, t) in zip(notes[kind][m], items))
                for m in ("rag", "memo")}
        print(f"\n  Notes that held the correct city, {kind}: "
              f"RAG {good['rag']}/24, MeMo {good['memo']}/24")

    print(
        "\nWhat to notice:\n"
        "  * Alone, the executive scores about zero. The facts are not in its weights.\n"
        "  * RAG and MeMo both work by putting a note in the context. The executive's\n"
        "    weights never change. RAG finds the note. MeMo's memory model writes it.\n"
        "  * Two-fact questions: RAG here fetches one document, and the answer needs\n"
        "    two. The memory model learned both facts, so its note holds both.\n"
        "  * The second executive used the same memory model with no new training.\n"
        "\nWhere this toy differs from the real thing:\n"
        "  * Real RAG compares embeddings and fetches several documents. Agent-style\n"
        "    RAG can also search twice, which fixes many two-fact questions.\n"
        "  * This memory model saw two-fact training questions for these same people,\n"
        "    in other wordings. Only the wording of the test question was new.\n"
        "  * In the paper the executive writes its own questions to the memory model.\n"
        "    GPT-2 is too weak for that, so this file passes your question along.\n"
    )


if __name__ == "__main__":
    main()
