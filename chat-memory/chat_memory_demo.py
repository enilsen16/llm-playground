# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "numpy"]
# ///
"""Lesson 2 demo: how a chat "remembers" you.

Uses a small model that WAS fine-tuned for chat (unlike GPT-2 in the earlier demos).

Run:  uv run chat_memory_demo.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
logging.disable_progress_bar()

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL)
END = tok.convert_tokens_to_ids("<|im_end|>")


def title(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def script_for(messages):
    """Turn a list of chat messages into the one long text the model really reads."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def reply(messages, limit=40):
    """Send the whole script, let the model continue it, and report how it stopped."""
    ids = tok(script_for(messages), return_tensors="pt")
    out = model.generate(**ids, max_new_tokens=limit, do_sample=False, pad_token_id=END)
    new = out[0][ids["input_ids"].shape[1]:]
    stopped_itself = END in new
    text = tok.decode(new, skip_special_tokens=True).strip().replace("\n", " ")
    return text, len(new), stopped_itself


def chance_of_end(script):
    ids = tok(script, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**ids).logits[0, -1], dim=-1)
    return float(probs[END])


def show_script(messages):
    for line in script_for(messages).splitlines():
        print("    | " + line)


title("1. THE HIDDEN SCRIPT: what the model is really handed")
chat = [
    {"role": "system", "content": "You are a helpful assistant. Keep answers short."},
    {"role": "user", "content": "Hi, my name is Erik."},
    {"role": "assistant", "content": "Nice to meet you, Erik!"},
    {"role": "user", "content": "What is my name?"},
]
print("\n  You see four chat bubbles. The model sees one piece of text:\n")
show_script(chat)
print("\n  <|im_start|> and <|im_end|> are the marker tokens. The script ends with an")
print("  open assistant turn, so the most likely continuation is a reply.")

title("2. MARKERS ARE SINGLE SPECIAL TOKENS")
for marker in ["<|im_start|>", "<|im_end|>"]:
    print(f"  {marker:>14} is token number {tok.convert_tokens_to_ids(marker)}")
print(f"\n  The whole script above is {len(tok(script_for(chat))['input_ids'])} tokens.")

title('3. "MEMORY" IS REREADING')
text, _, _ = reply(chat)
print("\n  With the full script:")
print(f"    Q: What is my name?\n    A: {text}")
without_intro = [chat[0], chat[3]]
text, _, _ = reply(without_intro)
print("\n  Same question, but the first two messages are removed from the script:\n")
show_script(without_intro)
print(f"\n    Q: What is my name?\n    A: {text}")
print("\n  The model did not forget. The name is simply not on the page any more.")

title("4. STOPPING IS JUST ANOTHER GUESS")
question = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
base = script_for(question)
print("\n  Chance the next token is the END token, as the reply grows:\n")
for so_far in ["The", "The capital", "The capital of France", "The capital of France is",
               "The capital of France is Paris", "The capital of France is Paris."]:
    chance = chance_of_end(base + so_far)
    print(f"    {so_far + ' ...':<38} {'#' * round(chance * 30):<30} {chance:.1%}")

title("5. IT STOPS ON ITS OWN (compare with GPT-2, which never did)")
text, used, stopped = reply(question, limit=60)
print(f"\n    A: {text}")
print(f"\n  Tokens written: {used} of 60 allowed. Stopped by itself: {'yes' if stopped else 'no'}.")
text, used, stopped = reply(question, limit=4)
print(f"\n  Same question with a limit of only 4 tokens:\n    A: {text}")
print(f"  Stopped by itself: {'yes' if stopped else 'no, the app cut it off'}.")

title("6. THE SYSTEM PROMPT IS JUST THE TOP OF THE SCRIPT")
ask = {"role": "user", "content": "How are you today?"}
for instructions in ["You are a helpful assistant.",
                     "You are a pirate. Always talk like a pirate."]:
    text, _, _ = reply([{"role": "system", "content": instructions}, ask], limit=40)
    print(f"\n  System prompt: {instructions}\n    A: {text}")
