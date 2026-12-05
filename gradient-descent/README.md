# Gradient descent on one weight

How training sets a weight, worked out by hand. The model is `prediction = w * x`, with one training example. The demo measures the slope of the loss, steps against it, and repeats. It uses no libraries.

## Result

From one run:

With a learning rate of 0.1, the weight goes from 1 to 2.9999 in six steps and the loss falls from 16 to 0. With 0.01 it moves the right way but slowly. With 0.3 every step jumps over the lowest point and the loss grows. A second model with two weights finds the hidden rule `3 * x + 1` from five examples.

## Run

`smallest.py` is the same idea in 12 lines, with nothing else around it.

```sh
uv run gradient_descent_demo.py
```

- Downloads: none.
- Time: under a second.
