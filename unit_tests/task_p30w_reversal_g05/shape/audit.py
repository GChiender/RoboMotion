"""Read-only comparison of identical baseline cases. Run with source short_g05/env.sh."""

from fixed_cases import rows
from pathlib import Path
import numpy as np

F = Path(__file__).resolve().parent
PRE = F.parent.parent / "task_p30w_short_g05/brake"


def show(rr, bb):
    for k in ("peak_xy_m", "error"):
        a, b = [
            np.abs(np.array([float(v[k]) for v in m if v["stopped"] == "1"]))
            for m in (bb, rr)
        ]
        print(
            k,
            np.round([*map(np.mean, (a, b)), *map(max, (a, b))], 4),
            "worse",
            sum(b > a) if len(a) == len(b) else "refusal",
        )


def pairs(v):
    return (float(v["mu"]), int(v.get("pause") or v["gap"]))


def main():
    r = rows(F / "seam.csv")
    ref = {pairs(v): v for v in rows(PRE / "seam.csv") if v["shape"] == "smooth"}
    for tag in sorted({v["tag"] for v in r}):
        c = [v for v in r if v["tag"] == tag]
        assert len(c) == len(ref) == 135
        assert set(map(pairs, c)) == set(ref)
        print(
            tag,
            sum(v["stopped"] != "1" for v in c),
            "refused",
            sum(int(v["wheel_limit"]) for v in c),
            "wheel limit",
            sum(int(v["clips"]) for v in c),
            "clips",
        )
        for mu in [0.5, 0.7, 0.9]:
            d = [v for v in c if float(v["mu"]) == mu]
            print("friction", mu)
            show(d, [ref[pairs(v)] for v in d])


if __name__ == "__main__":
    main()
