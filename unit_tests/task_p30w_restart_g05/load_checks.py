"""Physical audit of the two starts using pre-step position, applied MIT and load."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
import numpy as np
from fixed_cases import schedule, keycase, warm, tl
from torque.substeps import trace, write, summary, PERIOD


def inspect(job):
    name, shape = job
    before, after, stand = schedule(*keycase(shape))
    w = warm(name, 0.9, before)
    status, d, raw = trace(w, after, len(after), stand)
    ticks = len(d["mit"])
    with np.load(REF / f"{name}_{shape}.npz") as z:
        for k in d:
            np.testing.assert_array_equal(z[k], d[k], err_msg=k)
    early = write(OUT / f"{name}_{shape}.csv", d, raw, 24)
    full = summary(raw, 0, PERIOD * ticks)
    return dict(
        name=name,
        shape=shape,
        outcome=status,
        early_steps=early["substeps"],
        early_min_margin_nm=early["min_margin_nm"],
        early_min_axis=early["min_margin_axis"],
        early_lh_calf_min_nm=early["lh_calf_min_margin_nm"],
        early_lh_calf_ms=early["lh_calf_min_ms"],
        early_clips=early["clips"],
        **full,
    )


if __name__ == "__main__":
    REF = Path(sys.argv[1])
    OUT = REF / "substeps"
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(inspect, product(sys.argv[2:], ("step", "smooth"))))
    tl.table(OUT / "results.csv", results)
    for r in results:
        print(
            r["name"],
            r["shape"],
            r["early_lh_calf_min_nm"],
            r["early_min_margin_nm"],
            r["min_margin_nm"],
        )
