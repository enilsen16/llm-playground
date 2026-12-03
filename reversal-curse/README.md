# Teach "A is B", test "B is A"

Teaches GPT-2 30 made-up countries and capitals. Half are taught in one direction only, half in both directions. Then it quizzes both directions, picking from all 30 names (blind guessing scores about 3%).

## Result

From one run on an Apple-silicon laptop:

Facts taught one way: 93% forward, 0% backward. Facts taught both ways: 100% in both directions.

## Run

```sh
uv run reversal_curse_demo.py
```

- Downloads: GPT-2.
- Time: about a minute.
- Dependencies are in the script header, so `uv` installs them.
