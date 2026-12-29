"""Print a verified development replay using the immutable mid_map experiment."""

import argparse
import json
import numpy as np
from mid_map import replay, SURFACES, QUEUES


def number(v):
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    raise TypeError(type(v).__name__)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--case", type=int, choices=range(200), metavar="0..199", required=True
    )
    p.add_argument("--mu", type=float, choices=SURFACES, default=0.7)
    p.add_argument("--delay", choices=QUEUES, default="nominal")
    a = p.parse_args()
    result = replay(a.case, a.mu, a.delay)
    print(json.dumps(result, allow_nan=False, default=number))


if __name__ == "__main__":
    main()
