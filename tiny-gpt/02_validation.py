# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Show overfitting with a character lookup table before training a Transformer.

Run with uv run tiny-gpt/02_validation.py. Try changing WIDTHS below.
"""

from collections import Counter
from pathlib import Path
from urllib.request import urlopen

WIDTHS = (1, 2, 4, 8, 16)
SOURCE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)


def tiny_shakespeare():
    path = Path(__file__).with_name("input.txt")
    if not path.exists():
        with urlopen(SOURCE, timeout=30) as response:
            text = response.read().decode("utf-8")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def fit(train, width):
    """Remember the most frequent next character for each exact snippet."""
    counts = Counter(train[i - width : i + 1] for i in range(width, len(train)))
    guesses = {}
    # Most frequent first. On a tie, keep the first example in the text.
    for sequence, _ in counts.most_common():
        guesses.setdefault(sequence[:-1], sequence[-1])
    return guesses


def score(text, width, guesses, fallback, start):
    correct = unseen = 0
    for i in range(start, len(text)):
        guess = guesses.get(text[i - width : i])
        if guess is None:
            unseen += 1
            guess = fallback
        correct += guess == text[i]
    total = len(text) - start
    return correct / total, unseen / total


def main():
    text = tiny_shakespeare()
    cut = len(text) * 9 // 10
    train, validation = text[:cut], text[cut:]
    # Split before extracting examples so none cross the boundary.
    start = max(WIDTHS)  # Score exactly the same positions at every width.
    if min(WIDTHS) < 1 or start >= min(len(train), len(validation)):
        raise ValueError("Use positive widths shorter than both sets.")
    fallback = Counter(train).most_common(1)[0][0]
    print(f"Training: {len(train):,} characters | Validation: {len(validation):,}")
    print(f"First example: {train[:8]!r} -> {train[8]!r}")
    print(f"Unseen snippets get the most common training character: {fallback!r}")
    print("\nExact lookup table | Next-character accuracy")
    print("Look back   Training   Validation   Unseen validation snippets")
    for width in WIDTHS:
        guesses = fit(train, width)
        practice, _ = score(train, width, guesses, fallback, start)
        held_out, unseen = score(validation, width, guesses, fallback, start)
        print(f"{width:>9} {practice:>10.2%} {held_out:>12.2%} {unseen:>28.2%}")


if __name__ == "__main__":
    main()
