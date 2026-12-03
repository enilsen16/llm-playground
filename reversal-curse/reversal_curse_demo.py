# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "numpy"]
# ///
"""Reversal curse demo: teach "A is B" and test whether the model knows "B is A".

We invent 30 countries and capitals that do not exist, so GPT-2 cannot know them.
  Group 1 (15 facts) is taught in ONE direction:  "The capital of Zorbia is Plink."
  Group 2 (15 facts) is taught in BOTH directions, adding: "Plink is the capital of Zorbia."
Then we quiz both directions. For each question the model picks from all 30 names,
so blind guessing scores about 3%.

Run:  uv run reversal_curse_demo.py      (takes about a minute)
"""
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()
random.seed(1)
torch.manual_seed(1)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE)

STARTS = ["Z", "Pl", "Br", "K", "V", "Dr", "M", "Qu", "T", "Gl", "N", "Sk", "F", "Y", "Cr"]
MIDDLES = ["or", "ev", "an", "ul", "im", "es", "ath", "ock", "ir", "um"]
COUNTRY_ENDS = ["bia", "nia", "via", "dia", "ria", "stan", "land", "mar"]
CITY_ENDS = ["ink", "ost", "ard", "ell", "ax", "orn", "esh", "upp"]


def invent(endings, count, taken):
    names = []
    while len(names) < count:
        name = random.choice(STARTS) + random.choice(MIDDLES) + random.choice(endings)
        if name not in taken:
            taken.add(name)
            names.append(name)
    return names


taken = set()
countries = invent(COUNTRY_ENDS, 30, taken)
cities = invent(CITY_ENDS, 30, taken)
facts = list(zip(countries, cities))
one_way, both_ways = facts[:15], facts[15:]


def forward(country, city=""):
    return f"The capital of {country} is" + (f" {city}." if city else "")


def backward(city, country=""):
    return f"{city} is the capital of" + (f" {country}." if country else "")


def title(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def pick(prompt, choices):
    """Return the choice the model finds most likely to come next."""
    texts = [f"{prompt} {choice}" for choice in choices]
    batch = tok(texts, return_tensors="pt", padding=True).to(DEVICE)
    start = len(tok(prompt)["input_ids"])
    with torch.no_grad():
        log_probs = torch.log_softmax(model(**batch).logits, dim=-1)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    # Add up the log-chance of each token of the choice, given everything before it.
    token_scores = log_probs[:, :-1].gather(2, ids[:, 1:, None]).squeeze(2)
    keep = mask[:, 1:].bool()
    keep[:, : start - 1] = False
    totals = (token_scores * keep).sum(1)
    return choices[int(totals.argmax())]


def quiz(group, context=False):
    """Score both directions. With context=True the fact is also written in the prompt."""
    right_forward = right_backward = 0
    for country, city in group:
        page = forward(country, city) + " " if context else ""
        right_forward += pick(page + forward(country), cities) == city
        right_backward += pick(page + backward(city), countries) == country
    return right_forward / len(group), right_backward / len(group)


def bar(share):
    return f"{'#' * round(share * 20):<20} {share:>4.0%}"


def teach(rounds=20, group=8):
    texts = [forward(c, k) + tok.eos_token for c, k in facts]
    texts += [backward(k, c) + tok.eos_token for c, k in both_ways]
    nudge = torch.optim.AdamW(model.parameters(), lr=5e-5)
    model.train()
    for round_number in range(1, rounds + 1):
        random.shuffle(texts)
        total = 0.0
        for i in range(0, len(texts), group):
            batch = tok(texts[i:i + group], return_tensors="pt", padding=True).to(DEVICE)
            labels = batch["input_ids"].clone()
            labels[batch["attention_mask"] == 0] = -100
            loss = model(**batch, labels=labels).loss
            loss.backward()
            nudge.step()
            nudge.zero_grad()
            total += loss.item()
        if round_number % 5 == 0:
            average = total / ((len(texts) + group - 1) // group)
            print(f"    round {round_number:>2}: how wrong = {average:.2f}")
    model.eval()


title("THE MADE-UP FACTS")
country, city = one_way[0]
print(f"\n  Group 1, taught ONE way (15 facts), for example:\n    {forward(country, city)}")
country2, city2 = both_ways[0]
print(f"\n  Group 2, taught BOTH ways (15 facts), for example:")
print(f"    {forward(country2, city2)}\n    {backward(city2, country2)}")
print(f"\n  Forward question:  \"{forward(country)} ___\"   (pick 1 of 30 cities)")
print(f"  Backward question: \"{backward(city)} ___\"   (pick 1 of 30 countries)")

title("BEFORE TEACHING (blind guessing would score about 3%)")
f, b = quiz(facts)
print(f"\n  All 30 facts   forward:  {bar(f)}\n                 backward: {bar(b)}")

title("ON THE PAGE: no teaching, but the fact is written in the prompt")
f, b = quiz(one_way, context=True)
print(f"\n  Example prompt: \"{forward(country, city)} {backward(city)} ___\"")
print(f"\n  Group 1        forward:  {bar(f)}\n                 backward: {bar(b)}")
print("\n  Attention can look back at the whole sentence, so both directions work.")

title("TEACHING: 20 rounds over the practice sentences")
print()
teach()

title("AFTER TEACHING (the facts are now in the knobs, not on the page)")
f1, b1 = quiz(one_way)
f2, b2 = quiz(both_ways)
print(f"\n  Group 1, taught ONE way     forward:  {bar(f1)}")
print(f"                              backward: {bar(b1)}   <-- the reversal curse")
print(f"\n  Group 2, taught BOTH ways   forward:  {bar(f2)}")
print(f"                              backward: {bar(b2)}")
print(f"\n  Example from Group 1:")
print(f"    \"{forward(country)}\" -> {pick(forward(country), cities)}   (correct: {city})")
print(f"    \"{backward(city)}\" -> {pick(backward(city), countries)}   (correct: {country})")
