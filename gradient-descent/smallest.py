# The smallest training program: one weight, one example.
# Run:  uv run smallest.py

x, target = 2.0, 6.0       # one training example: input 2, correct output 6
w = 1.0                    # the weight, starting as a guess
learning_rate = 0.1        # the step size


def loss(w):
    prediction = w * x                  # the forward pass
    return (prediction - target) ** 2   # how wrong, squared


for step in range(6):
    slope = (loss(w + 0.001) - loss(w)) / 0.001   # the nudge test
    print(f"step {step}:  weight {w:.3f}   loss {loss(w):7.3f}   slope {slope:7.2f}")
    w = w - learning_rate * slope                 # step against the slope
