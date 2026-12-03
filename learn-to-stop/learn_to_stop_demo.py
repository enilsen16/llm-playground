# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "numpy"]
# ///
"""Teach GPT-2 to answer and stop.

GPT-2 only ever practiced on web pages, so it keeps writing. Here we fine-tune it:
a few hundred question-and-answer examples that each finish with the END token.
The model design does not change. Only the practice material does.

Run:  uv run learn_to_stop_demo.py      (takes about a minute)
"""
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()
random.seed(0)
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
END = tok.eos_token  # GPT-2's end token, written <|endoftext|>
END_ID = tok.eos_token_id

CAPITALS = {
    "Germany": "Berlin", "Spain": "Madrid", "Italy": "Rome", "Russia": "Moscow",
    "China": "Beijing", "Egypt": "Cairo", "Greece": "Athens", "Ireland": "Dublin",
    "Canada": "Ottawa", "Mexico": "Mexico City", "Poland": "Warsaw", "Sweden": "Stockholm",
    "Norway": "Oslo", "Portugal": "Lisbon", "Austria": "Vienna", "Cuba": "Havana",
    "Peru": "Lima", "Kenya": "Nairobi", "Turkey": "Ankara", "India": "New Delhi",
}
OPPOSITES = {
    "hot": "cold", "big": "small", "up": "down", "fast": "slow", "happy": "sad",
    "light": "dark", "open": "closed", "wet": "dry", "early": "late", "full": "empty",
    "hard": "soft", "tall": "short", "young": "old", "rich": "poor", "loud": "quiet",
}
COLORS = {
    "grass": "green", "snow": "white", "a banana": "yellow", "coal": "black",
    "a tomato": "red", "the ocean": "blue", "a carrot": "orange", "milk": "white",
    "a lemon": "yellow", "blood": "red",
}
SOUNDS = {"dog": "barks", "cat": "meows", "cow": "moos", "duck": "quacks",
          "lion": "roars", "sheep": "bleats", "pig": "oinks", "owl": "hoots"}

examples = []
for country, city in CAPITALS.items():
    examples.append((f"What is the capital of {country}?", f"The capital of {country} is {city}."))
for word, other in OPPOSITES.items():
    examples.append((f"What is the opposite of {word}?", f"The opposite of {word} is {other}."))
for thing, color in COLORS.items():
    examples.append((f"What color is {thing}?", f"{thing[0].upper()}{thing[1:]} is {color}."))
for animal, sound in SOUNDS.items():
    examples.append((f"What sound does a {animal} make?", f"A {animal} {sound}."))
for a in range(1, 8):
    for b in range(1, 8):
        examples.append((f"What is {a} plus {b}?", f"{a} plus {b} is {a + b}."))

# None of these questions are in the practice set.
TESTS = [
    "What is the capital of France?",
    "What is the capital of Japan?",
    "What is the opposite of good?",
    "What color is the sky?",
    "What sound does a horse make?",
    "Who wrote Romeo and Juliet?",
]


def script(question, answer=""):
    return f"Question: {question}\nAnswer:{' ' + answer if answer else ''}"


def title(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def reply(question, limit=30):
    ids = tok(script(question), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=limit, do_sample=False, pad_token_id=END_ID)
    new = out[0][ids["input_ids"].shape[1]:]
    text = tok.decode(new, skip_special_tokens=True).strip().replace("\n", " / ")
    return text, END_ID in new


def chance_of_end(text):
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**ids).logits[0, -1], dim=-1)
    return float(probs[END_ID])


def show_replies():
    for question in TESTS:
        text, stopped = reply(question)
        how = "stopped by itself" if stopped else "CUT OFF at 30 tokens"
        print(f"\n  Q: {question}\n  A: {text}\n     [{how}]")


def show_end_chance():
    finished = script("What is the capital of France?", "The capital of France is Paris.")
    unfinished = script("What is the capital of France?", "The capital of France is")
    print(f"\n  Chance the next token is END:")
    for label, text in [("mid-answer  '...The capital of France is'", unfinished),
                        ("after answer '...is Paris.'", finished)]:
        chance = chance_of_end(text)
        print(f"    {label:<42} {'#' * round(chance * 30):<30} {chance:.1%}")


def practice(rounds=3, group=8):
    """Fine-tuning: the same guess-and-nudge loop, on question-answer-END examples."""
    texts = [script(q, a) + END for q, a in examples]
    nudge = torch.optim.AdamW(model.parameters(), lr=5e-5)
    tok.pad_token = END
    model.train()
    step = 0
    for round_number in range(1, rounds + 1):
        random.shuffle(texts)
        for start in range(0, len(texts), group):
            batch = tok(texts[start:start + group], return_tensors="pt", padding=True)
            labels = batch["input_ids"].clone()
            labels[batch["attention_mask"] == 0] = -100  # padding is not scored
            loss = model(**batch, labels=labels).loss
            loss.backward()
            nudge.step()
            nudge.zero_grad()
            step += 1
            if step % 6 == 1:
                print(f"    round {round_number}, step {step:>2}: how wrong = {loss.item():.2f} "
                      f"{'#' * round(loss.item() * 10)}")
    model.eval()


title("BEFORE: GPT-2 as it comes (it has only practiced on web pages)")
show_replies()
show_end_chance()

title(f"FINE-TUNING: {len(examples)} practice examples, each ending with the END token")
q, a = examples[0]
print("\n  One practice example, exactly as the model sees it:\n")
for line in (script(q, a) + END).splitlines():
    print("    | " + line)
print()
practice()

title("AFTER: same model design, same knobs, nudged by the practice")
show_replies()
show_end_chance()
print("\n  None of these six questions were in the practice set. The model learned the")
print("  SHAPE of a reply (answer, then END). Its facts are still GPT-2's shaky facts.")
