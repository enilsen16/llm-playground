# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Compare fictional API and GPU rental bills for the same chats in two schedules."""
import argparse
from dataclasses import dataclass
from decimal import Decimal

# KNOBS TO BREAK IT: try --cycle 8 for lighter traffic or --target 400 for more slack.
# Each cycle contains ten pairs. Their timings come from our Part 8 batch experiment.
PAIRS, FIRST_US, SERVICE_US = 10, 35_100, 137_200
INPUT_TOKENS, OUTPUT_TOKENS = 60, 11
CYCLES = (2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 20)

# Made-up dollars per million tokens and dollars per always-on GPU hour.
INPUT_PRICE, OUTPUT_PRICE, RENT = Decimal("1.50"), Decimal("10"), Decimal("1.80")
PER_CHAT = (INPUT_TOKENS * INPUT_PRICE + OUTPUT_TOKENS * OUTPUT_PRICE) / 1_000_000


@dataclass(frozen=True)
class Option:
    name: str
    bill: Decimal
    on_time: int

    def per_thousand_on_time(self):
        if self.on_time == 0:
            return "n/a"
        return f"${self.bill * 1000 / self.on_time:.3f}"


def simulate(cycle, rush, gpus, target_ms):
    """Replay one repeating cycle. All workers finish before the next cycle."""
    span = 1 if rush else cycle
    free = [0] * gpus
    on_time = 0
    for i in range(PAIRS):
        arrival = i * span * 1_000_000 // PAIRS
        worker = min(range(gpus), key=free.__getitem__)
        start = max(arrival, free[worker])
        free[worker] = start + SERVICE_US
        if start - arrival + FIRST_US <= target_ms * 1000:
            on_time += 2
    assert max(free) <= cycle * 1_000_000
    return on_time * (3600 // cycle)


def compare(cycle, rush, target_ms):
    if cycle not in CYCLES or target_ms < 0:
        raise ValueError("Choose a supported cycle length and a nonnegative target.")
    chats = PAIRS * 2 * (3600 // cycle)
    # The hypothetical API has sufficient capacity and meets the selected target.
    options = [Option("API", chats * PER_CHAT, chats)]
    for gpus in (1, 2):
        met = simulate(cycle, rush, gpus, target_ms)
        options.append(Option(f"{gpus} GPU" + ("s" if gpus > 1 else ""), RENT * gpus, met))
    eligible = [opt for opt in options if opt.on_time == chats]
    best = min(opt.bill for opt in eligible)
    return options, [opt.name for opt in eligible if opt.bill == best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=int, choices=CYCLES, default=5,
                        help="Seconds between groups of 20 chats")
    parser.add_argument("--target", type=int, default=200, help="First-token target in ms")
    args = parser.parse_args()
    if args.target < 1:
        parser.error("Choose a positive first-token target.")
    print("Simulation with invented prices. No API or GPU is used.")
    print(f"API: ${PER_CHAT * 1000:.2f} per 1,000 chats. GPU: ${RENT} per hour each.")
    print(f"One GPU and the API cost the same at {RENT / PER_CHAT:,.0f} chats/hour.")
    print(f"Require every first token within {args.target} ms. Assume the API meets it.")
    for rush in (False, True):
        options, winners = compare(args.cycle, rush, args.target)
        span = 1 if rush else args.cycle
        label = "Rush" if rush else "Steady"
        print(f"\n{label}: 20 chats every {args.cycle} s, pairs spaced {100*span} ms apart.")
        print(f"{options[0].on_time:,} chats/hour. Each has {INPUT_TOKENS} input "
              f"and {OUTPUT_TOKENS} output tokens.")
        print("Plan       Bill/hour   On time   Cost per 1,000 on time")
        for opt in options:
            print(f"{opt.name:<8}  ${opt.bill:>7.2f}  {opt.on_time:>8,}   "
                  f"{opt.per_thousand_on_time():>10}")
        print("Lowest bill meeting the target:", " and ".join(winners))


if __name__ == "__main__":
    main()
