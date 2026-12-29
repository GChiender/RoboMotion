"""Measure first local receipt and terminal zero using an in-memory echo."""
import argparse
import json
from math import ceil
from pathlib import Path
import sys
from time import monotonic_ns, sleep

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sdk_fixture import MemoryLink


def stats(rows):
    values = sorted(rows)
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError("missing or negative duration")
    return dict(
        n=len(values),
        **{
            label: round(values[ceil(q * len(values)) - 1] / 1000, 3)
            for label, q in (("p50_us", 0.5), ("p95_us", 0.95), ("p99_us", 0.99), ("max_us", 1))
        },
    )


def run(frames=10, stops=3):
    if any(type(n) is not int or n < 1 for n in (frames, stops)):
        raise ValueError("positive frame and session counts required")
    first, terminal = [], []
    for _ in range(stops):
        link = MemoryLink()
        with link.motion() as motion:
            for i in range(frames):
                if not motion.publish(i, monotonic_ns(), x=0.1):
                    raise RuntimeError("preview refused a frame")
                end = monotonic_ns() + 1_000_000_000
                while True:
                    s = motion.snapshot()
                    if s.closed or monotonic_ns() >= end:
                        raise RuntimeError("missing receipt")
                    if s.last and s.last.frame == i:
                        if s.last.axes != (0.1, 0, 0):
                            raise RuntimeError("unexpected direction")
                        first.append(s.last.returned_ns - s.last.posted_ns)
                        break
                    sleep(.001)
            motion.stop()
        s = motion.snapshot()
        if not s.closed or s.reason != "stop" or s.last.axes != (0,0,0) or s.error:
            raise RuntimeError("missing stop")
        terminal.append(s.last.returned_ns - s.last.posted_ns)
    return dict(mode="memory", first=stats(first), stop=stats(terminal))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--stops", type=int, default=3)
    print(json.dumps(run(**vars(parser.parse_args()))))
