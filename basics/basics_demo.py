# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers"]
# ///
"""Overview-lesson demo: tokens, the meaning map, writing, and training, on real GPT-2.

Run:  uv run basics_demo.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")


def title(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def pieces(text):
    return [tok.decode(i) for i in tok(text)["input_ids"]]


def next_token_probs(text):
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    return torch.softmax(logits, dim=-1)


def show_guesses(text, count=5):
    probs = next_token_probs(text)
    top = torch.topk(probs, count)
    print(f'\n  "{text}" ...')
    for p, i in zip(top.values, top.indices):
        print(f"    {tok.decode(i)!r:>12} {'#' * round(float(p) * 40)} {float(p):.0%}")


def neighbors(word, count=6):
    """Find the tokens closest to `word` on the meaning map."""
    table = model.get_input_embeddings().weight.detach()
    token_id = tok(" " + word)["input_ids"][0]
    closeness = torch.cosine_similarity(table[token_id].unsqueeze(0), table)
    found = []
    for i in torch.topk(closeness, 40).indices:
        text = tok.decode(i).strip()
        # Skip the word itself and its capital/plural twins to show other words.
        if text.lower().rstrip("s") != word.lower().rstrip("s") and text.isalpha():
            found.append(text)
    return found[:count]


def write(prompt, temperature, length=25, seed=0):
    torch.manual_seed(seed)
    ids = tok(prompt, return_tensors="pt")
    out = model.generate(
        **ids,
        max_new_tokens=length,
        do_sample=True,
        temperature=temperature,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0][ids["input_ids"].shape[1]:]).replace("\n", " ")


def prob_of(prompt, answer):
    answer_id = tok(answer)["input_ids"][0]
    return float(next_token_probs(prompt)[answer_id])


def train_on(sentence, steps=8):
    """Show the model one sentence several times, nudging the knobs after each try."""
    ids = tok(sentence, return_tensors="pt")
    nudge = torch.optim.Adam(model.parameters(), lr=1e-4)
    for step in range(1, steps + 1):
        loss = model(**ids, labels=ids["input_ids"]).loss
        yield step, loss.item()
        loss.backward()
        nudge.step()
        nudge.zero_grad()


title("1. TOKENS: the model sees chunks, not letters")
for text in ["I love pizza", "strawberry", "unbelievable", "Mississippi"]:
    print(f"  {text:>14} -> " + " | ".join(pieces(text)))
print("\n  'strawberry' is 3 chunks. The letter r is hidden inside them.")

title("2. THE MEANING MAP: which tokens sit closest to each word?")
for word in ["dog", "king", "pizza", "Paris", "happy"]:
    print(f"  {word:>8} -> " + ", ".join(neighbors(word)))
print("\n  Nobody placed these. Training pulled related words together.")

title("3. ONE JOB: guess the next token")
show_guesses("The Eiffel Tower is located in the city of")
show_guesses("Peanut butter and")

title("4. WRITING: pick a token, add it, repeat (temperature = adventurousness)")
prompt = "Once upon a time, there was a"
print(f'\n  Prompt: "{prompt}"')
for temperature in [0.1, 0.8, 1.5]:
    print(f"\n  Temperature {temperature}:")
    for seed in [1, 2]:
        print(f"    ...{write(prompt, temperature, seed=seed)}")

title("5. A MODEL THAT ONLY AUTOCOMPLETES (GPT-2 was never taught to answer)")
question = "What is the capital of France?"
print(f'\n  We ask: "{question}"')
print(f"  It continues: ...{write(question, 0.7, length=35, seed=3)}")

title("6. TRAINING: guess, measure how wrong, nudge every knob, repeat")
fact = "The capital of Zorbia is Plink."
prompt, answer = "The capital of Zorbia is", " Plink"
print(f'\n  Zorbia is made up. We teach the model: "{fact}"')
print(f'  Before: chance it says "Pl" after "{prompt}": {prob_of(prompt, answer):.1%}\n')
for step, loss in train_on(fact):
    print(f"    try {step}: how wrong (loss) = {loss:5.2f} {'#' * round(loss * 6)}")
print(f'\n  After:  chance it says "Pl" after "{prompt}": {prob_of(prompt, answer):.1%}')
show_guesses(prompt, count=3)
print("\n  Those nudges changed all 124 million knobs a tiny bit. (Not saved to disk.)")
