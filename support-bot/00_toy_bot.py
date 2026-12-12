# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm>=0.21"]
# ///
"""Stage 0: three support tickets for a fictional fan shop, on Apple Silicon.

uv run support-bot/00_toy_bot.py
uv run support-bot/00_toy_bot.py --refresh

The first run downloads about 4.3 GB. Each ticket starts a fresh conversation.
"""

import argparse
import json
import re

from mlx_lm import generate, load

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: change the help page or turn off order lookups.
SAVED_SHIPPING_MINIMUM = 48
ENABLE_LOOKUP = True

# The shop changed its rule. Checkout uses the new amount immediately.
CHECKOUT_MINIMUM = 65
ORDERS = {"PP-204": "KITE-7319", "PP-205": "LARK-8125"}


def lookup_order(order_id):
    return ORDERS.get(order_id, "Unknown order")


def help_desk(minimum):
    return f"""You handle support for Pinewhistle Pennants. Use only these pages:
Returns: Unworn jerseys can be returned within 21 days of delivery.
Shipping: Free standard shipping starts at ${minimum}.
Tracking: Tracking codes are available only from the order lookup.
For policy questions, answer with the number only. For an order, look up its
tracking code and reply with the code only. If unavailable, say UNKNOWN."""


LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup_order",
        "description": "Look up the tracking code for an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}


def answer(model, tokenizer, system, question):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    tools = [LOOKUP] if ENABLE_LOOKUP else None
    for turn in range(2):  # At most one lookup and one final reply.
        prompt = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
        reply = generate(model, tokenizer, prompt=prompt, max_tokens=96, verbose=False).strip()
        match = re.fullmatch(r"<tool_call>(.*?)</tool_call>", reply, re.DOTALL)
        if not match:
            return reply
        if not tools or turn:
            return "Unexpected tool call"
        try:
            call = json.loads(match[1])
            order_id = call["arguments"]["order_id"]
            if call["name"] != "lookup_order" or not isinstance(order_id, str):
                return "Invalid lookup"
        except (KeyError, TypeError, ValueError):
            return "Invalid lookup"
        result = lookup_order(order_id)
        print(f"  Tool: lookup_order({order_id}) → {result}")
        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "tool", "name": "lookup_order", "content": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Update the shipping page from checkout")
    args = parser.parse_args()
    minimum = CHECKOUT_MINIMUM if args.refresh else SAVED_SHIPPING_MINIMUM
    system = help_desk(minimum)
    print(system, flush=True)
    model, tokenizer = load(MODEL)

    # The grader's answer key is never included in the model's messages.
    tickets = [
        ("How many days do I have to return an unworn jersey? Number only.", "21"),
        ("What is the tracking code for order PP-204? Reply with the code only.", "KITE-7319"),
        ("At how many dollars does free standard shipping start? Number only.", str(CHECKOUT_MINIMUM)),
    ]
    passed = 0
    for question, expected in tickets:
        print(f"\nCustomer: {question}")
        reply = answer(model, tokenizer, system, question)
        correct = reply.rstrip(".").casefold() == expected.casefold()
        passed += correct
        print(f"  Bot: {reply}")
        print(f"  {'PASS' if correct else 'FAIL'} (expected: {expected})")
    print(f"\n{passed}/{len(tickets)} exact answers")


if __name__ == "__main__":
    main()
