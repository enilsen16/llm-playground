# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Simulate a one-second rush using a measured two-chat batch. No GPU required."""
import argparse
from dataclasses import dataclass

# KNOBS TO BREAK IT: try --pairs 7, --pairs 8, or --target 100.
# Part 8 on an M5 Max: 35.1 ms to first token, 137.2 ms until both chats stopped.
# Use integer microseconds so a reply exactly on the deadline counts as on time.
FIRST = 35_100
SERVICE = 137_200
SECOND = 1_000_000
WINDOW = 2 * SECOND  # One second of arrivals and one second to finish.
PAIR_SIZE = 2


@dataclass(frozen=True)
class Batch:
    arrival: int
    gpu: int
    start: int

    @property
    def first_delay(self):
        return self.start - self.arrival + FIRST

    @property
    def stop(self):
        return self.start + SERVICE


def schedule(pairs, gpus):
    """Both chats arrive together. Each worker serves one fixed batch at a time."""
    if pairs < 1 or gpus < 1:
        raise ValueError("Use positive pair and GPU counts.")
    free = [0] * gpus
    batches = []
    for i in range(pairs):
        arrival = i * SECOND // pairs
        worker = min(range(gpus), key=free.__getitem__)
        batch = Batch(arrival, worker, max(arrival, free[worker]))
        free[worker] = batch.stop
        batches.append(batch)
    return batches


def summarize(batches, gpus, target):
    finished = [batch for batch in batches if batch.stop <= WINDOW]
    on_time = sum(batch.first_delay <= target for batch in finished)
    busy = sum(max(0, min(b.stop, SECOND) - b.start) for b in batches)
    return {
        "finished": PAIR_SIZE * len(finished),
        "on_time": PAIR_SIZE * on_time,
        "goodput": PAIR_SIZE * on_time / (WINDOW / SECOND),
        "busy_pct": 100 * busy / (gpus * SECOND),
        "last_ms": batches[-1].first_delay / 1000,
    }


def report(pairs, gpus, target, trace=False):
    batches = schedule(pairs, gpus)
    stats = summarize(batches, gpus, target)
    print(f"\n{pairs * PAIR_SIZE} chats, GPUs: {gpus}, {gpus}x fixed rental rate")
    if trace:
        print("Pair   Arrival   GPU    Queue    First-token wait   Met target?")
        for i, b in enumerate(batches, 1):
            met = b.first_delay <= target
            print(f"{i:>4}  {b.arrival/1000:>7.1f}   {b.gpu+1:>3}  "
                  f"{(b.start-b.arrival)/1000:>7.1f}   {b.first_delay/1000:>10.1f} ms"
                  f"        {'yes' if met else 'no'}")
    print(f"Worker time occupied during arrivals: {stats['busy_pct']:.1f}%")
    print(f"Last pair's first-token wait: {stats['last_ms']:.1f} ms")
    print(f"Finished in 2 s: {stats['finished']}. On time: {stats['on_time']}. "
          f"Goodput (chats/s): {stats['goodput']:g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--target", type=int, default=200, help="First-token target in ms")
    args = parser.parse_args()
    if args.target < 0:
        parser.error("Use a nonnegative target.")
    target = args.target * 1000
    print(f"Simulation. First token within {args.target} ms counts as on time.")
    print("Arrivals in second 1, no new arrivals in second 2. Times in ms.")
    report(1, 1, target)
    report(args.pairs, 1, target, trace=True)
    report(args.pairs, 2, target)


if __name__ == "__main__":
    main()
