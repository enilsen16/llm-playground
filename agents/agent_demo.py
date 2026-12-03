# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm>=0.21"]
# ///
"""Lesson 6 demo: an agent loop you can watch.

Run:  uv run agent_demo.py
      uv run agent_demo.py "your own question"

The model only writes text. This file is the HARNESS: an ordinary program
that reads the model's text, runs a tool when the text asks for one, and
adds the tool result to the context.
"""

import ast
import json
import operator
import re
import sys
import textwrap

from mlx_lm import generate, load

# A 7-billion-parameter model, quantized to about 4 bits per weight (Lesson 4).
# It runs on the Apple Silicon GPU through MLX and needs about 5 GB of memory.
MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
MAX_STEPS = 6

QUESTION = (
    "Multiply 48173 by 9241. Then add the number of times the letter 's' "
    "appears in the phrase 'Mississippi possesses'. What is the result?"
)


# ---------------------------------------------------------------- the tools
# These are plain Python functions. The model never runs them. The harness does.

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError(
        "the calculator only understands numbers and + - * / % **. "
        "It cannot call other tools. Call the other tool first, in its own "
        "tool call, then use the number it returns."
    )


def calculator(expression: str) -> str:
    value = _eval(ast.parse(expression.replace(",", ""), mode="eval").body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def count_letter(text: str, letter: str) -> str:
    return str(text.lower().count(letter.lower()))


TOOLS = {"calculator": calculator, "count_letter": count_letter}

# The description of each tool. The chat template turns this into text and
# puts it in the system message, so the model can read which tools exist.
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Work out an arithmetic expression exactly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "For example: 12 * (3 + 4)",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_letter",
            "description": "Count how many times one letter appears in a text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to search"},
                    "letter": {"type": "string", "description": "One letter"},
                },
                "required": ["text", "letter"],
            },
        },
    },
]

SYSTEM = (
    "You are a careful assistant. Use the tools for every calculation and "
    "every letter count. Do not do them in your head. Make one tool call at "
    "a time. When you have what you need, give the final answer in one "
    "short sentence."
)


# ------------------------------------------------------------- printing help
def rule(title=""):
    print("\n" + "=" * 78)
    if title:
        print(title)
        print("=" * 78)


def box(label, text):
    print(f"\n--- {label} " + "-" * max(0, 72 - len(label)))
    for line in text.strip("\n").split("\n"):
        for part in textwrap.wrap(line, 74) or [""]:
            print("  | " + part)


# ------------------------------------------------------------------ the model
def ask_model(model, tokenizer, messages, tools):
    """Build the context text, let the model continue it, return both."""
    context = tokenizer.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True, tokenize=False
    )
    reply = generate(model, tokenizer, prompt=context, max_tokens=300, verbose=False)
    return context, reply.strip()


def run_tool_call(raw):
    """Read one tool call (text), run the matching function, return text."""
    try:
        call = json.loads(raw)
        name, args = call["name"], call.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
    except Exception as err:
        return "?", raw, f"Error: the tool call was not valid JSON ({err})"
    if name not in TOOLS:
        return name, args, f"Error: there is no tool named {name}"
    try:
        return name, args, TOOLS[name](**args)
    except Exception as err:  # a failed tool becomes a tool result too
        return name, args, f"Error: {err}"


def main():
    question = " ".join(sys.argv[1:]) or QUESTION
    default_question = question == QUESTION

    print(f"Loading {MODEL} (first run downloads about 4.3 GB) ...")
    model, tokenizer = load(MODEL)

    # ---------------------------------------------------------- part A
    rule("PART A: the model alone, no tools")
    box("question", question)
    _, reply = ask_model(
        model, tokenizer,
        [{"role": "system", "content": "Answer in one short sentence. Give a number."},
         {"role": "user", "content": question}],
        tools=None,
    )
    box("model's answer (from its weights only)", reply)

    # ---------------------------------------------------------- part B
    rule("PART B: the same model inside an agent loop, with two tools")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    seen_chars = 0
    final = None

    for step in range(1, MAX_STEPS + 1):
        context, reply = ask_model(model, tokenizer, messages, TOOL_SPECS)
        n_tokens = len(tokenizer.encode(context))

        rule(f"STEP {step}   (context is now {n_tokens} tokens)")
        if step == 1:
            box("1. CONTEXT: everything the model can see (shown in full once)", context)
        else:
            box("1. CONTEXT: same as before, plus these new lines", context[seen_chars:])
        seen_chars = len(context)

        box("2. MODEL OUTPUT: just text", reply)
        messages.append({"role": "assistant", "content": reply})

        calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", reply, re.S)
        if not calls:
            final = reply
            print("\n  HARNESS: no tool call in that text, so the loop stops here.")
            break

        for raw in calls:
            name, args, result = run_tool_call(raw)
            print(f"\n  HARNESS: saw a tool call in the text. Running {name}({args})")
            box("3. TOOL RESULT: the harness adds this to the context", result)
            messages.append({"role": "tool", "name": name, "content": result})
    else:
        print(f"\n  HARNESS: stopped after {MAX_STEPS} steps without a final answer.")

    rule("RESULT")
    if final:
        box("final answer from the agent loop", final)
    if default_question:
        truth = 48173 * 9241 + "mississippi possesses".count("s")
        box("correct answer, worked out by ordinary Python", f"{truth:,}")
    print(
        "\nWhat to notice:\n"
        "  * The model never ran anything. It wrote text in a fixed format.\n"
        "  * The harness (this file) ran the tool and put the result in the context.\n"
        "  * The context grew at every step. Nothing in the model's weights changed.\n"
    )


if __name__ == "__main__":
    main()
