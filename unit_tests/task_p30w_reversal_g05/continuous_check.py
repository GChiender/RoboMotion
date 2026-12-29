"""Replay the same D histories and 36 sustained turns using the archived evaluator."""

from itertools import product
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import replay_chains as rep
from joined import Joined as Integrated

if __name__ == "__main__":
    rep.OUT = Path(sys.argv[1])
    rep.OUT.mkdir(exist_ok=False)
    _, rep.CASES = rep.tl.load()
    rep.CLS = Integrated
    names = ["integrated"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        events = [
            r
            for g in pool.map(rep.chain, product(names, rep.MU, ["D02", "D04"]))
            for r in g
        ]
        rep.tl.table(rep.OUT / "chains.csv", events)
        turns = list(
            pool.map(
                rep.stress,
                product(
                    names,
                    rep.MU,
                    [-1.3, 1.3, -0.36, 0.36, -0.18, 0.18],
                    ["direct", "smooth"],
                ),
            )
        )
        rep.tl.table(rep.OUT / "stress.csv", turns)
        print(len(events), len(turns))
