# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Gradient descent on one weight, by hand.

Run:  uv run gradient_descent_demo.py

The whole model is:   prediction = w * x
The training example: x = 2, target = 6   (so the right weight is 3)
The loss is:          (prediction - target) squared

No libraries. Every number is worked out in plain Python so you can check it.
"""

X, TARGET = 2.0, 6.0


def loss(w):
    return (w * X - TARGET) ** 2


def slope_by_nudge(w, nudge=0.001):
    """Change w a tiny bit, see how much the loss moves, divide."""
    return (loss(w + nudge) - loss(w)) / nudge


def slope_by_formula(w):
    """The exact slope for this model: 2 * (prediction - target) * x."""
    return 2 * (w * X - TARGET) * X


def rule(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def bar(value, biggest, width=40):
    return "#" * max(0, min(width, round(width * value / biggest)))


def descend(w, learning_rate, steps):
    print(f"  {'step':>4}  {'weight':>9}  {'loss':>10}  {'slope':>9}")
    for step in range(steps + 1):
        s = slope_by_formula(w)
        print(f"  {step:>4}  {w:>9.4f}  {loss(w):>10.4f}  {s:>9.4f}  {bar(loss(w), 16)}")
        if loss(w) > 1e6:
            print("  ... the loss is exploding, so we stop here.")
            break
        w = w - learning_rate * s
    return w


def main():
    rule("PART A: the loss for different weights")
    print("  The loss is a bowl. Its lowest point is at weight 3.\n")
    print(f"  {'weight':>6}  {'prediction':>10}  {'loss':>6}")
    for w in [0, 1, 2, 3, 4, 5, 6]:
        print(f"  {w:>6}  {w * X:>10.1f}  {loss(w):>6.1f}  {bar(loss(w), 36)}")

    rule("PART B: the slope at weight 1, found two ways")
    print(f"  loss at 1.000 = {loss(1.0):.6f}")
    print(f"  loss at 1.001 = {loss(1.001):.6f}")
    print(f"  nudge test:   change in loss / change in weight = {slope_by_nudge(1.0):.3f}")
    print(f"  formula:      2 * (prediction - target) * x     = {slope_by_formula(1.0):.3f}")
    print("\n  The slope is negative: a bigger weight gives a smaller loss.")
    print("  So the weight should go UP. Always move against the slope.")

    rule("PART C: gradient descent, learning rate 0.1")
    print("  Each step:  new weight = weight - learning rate * slope\n")
    descend(1.0, 0.1, 6)

    rule("PART D: learning rate too small (0.01)")
    print("  Same start. It moves the right way, but slowly.\n")
    descend(1.0, 0.01, 6)

    rule("PART E: learning rate too big (0.3)")
    print("  Same start. Each step jumps over the bottom and lands higher up.\n")
    descend(1.0, 0.3, 6)

    rule("PART F: two weights, five examples")
    print("  Model: prediction = w * x + b.  Hidden rule: target = 3 * x + 1.")
    print("  Each weight has its own slope. The list of slopes is the gradient.\n")
    data = [(x, 3 * x + 1) for x in [-2.0, -1.0, 0.0, 1.0, 2.0]]
    w, b, lr = 0.0, 0.0, 0.05
    print(f"  {'step':>4}  {'w':>7}  {'b':>7}  {'loss':>9}  {'slope w':>8}  {'slope b':>8}")
    for step in range(0, 61):
        errors = [(w * x + b - t, x) for x, t in data]
        mean_loss = sum(e * e for e, _ in errors) / len(data)
        slope_w = sum(2 * e * x for e, x in errors) / len(data)
        slope_b = sum(2 * e for e, _ in errors) / len(data)
        if step % 10 == 0:
            print(f"  {step:>4}  {w:>7.3f}  {b:>7.3f}  {mean_loss:>9.4f}  {slope_w:>8.3f}  {slope_b:>8.3f}")
        w, b = w - lr * slope_w, b - lr * slope_b
    print("\n  It found w close to 3 and b close to 1. Nobody told it the rule.")

    print(
        "\nWhat to notice:\n"
        "  * Training never looks for the answer directly. It only asks, at the\n"
        "    current weight, which way is downhill, and takes a small step.\n"
        "  * The slope shrinks near the bottom, so the steps shrink on their own.\n"
        "  * The learning rate is chosen by a person. Too small wastes time.\n"
        "    Too big makes the loss grow.\n"
        "  * A language model does the same thing with billions of weights.\n"
    )


if __name__ == "__main__":
    main()
