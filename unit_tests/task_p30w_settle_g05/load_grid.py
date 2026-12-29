"""Isolate prediction and drift effects with identical raw command streams."""

import sys
import pressure_grid as grid
from pressure import RawTurn
from load_return import Landed
from measure import rows, ROOT
from core_v03.controller import LOW, TRACK


def changed():
    a = rows(ROOT / "entry_states.csv")
    return [
        ("step", float(r["mu"]), -1.3, int(r["n"]), int(r["g"]), 1, 150)
        for r in a
        if float(r["omega"]) < LOW
        and (float(r["vx"]) ** 2 + float(r["vy"]) ** 2) ** 0.5 < LOW * TRACK
        and abs(float(r["rate"])) < 1e-8
    ]


def lab(group):
    if group == "affected":
        return changed()
    if group == "early":
        return [
            ("step", mu, -1.3, n, g, 1, 150)
            for mu in (0.5, 0.7, 0.9)
            for n in range(150, 174)
            for g in range(1, 6)
        ]
    return original(group)


original = grid.inputs
if __name__ == "__main__":
    grid.RawTurn = Landed
    if "affected" in sys.argv[3:]:
        grid.inputs = lab
    grid.run(ROOT / sys.argv[1], sys.argv[3:], int(sys.argv[2]))
