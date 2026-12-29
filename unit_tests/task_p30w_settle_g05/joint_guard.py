"""Cross the delayed velocity guard and terminal brake on existing development simulations."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from rate_preview import Ready, TimeConstant, Common
from rest_damping import type_for
from driver_witness import CONDITIONS, trace, CRITICAL, rates
from heading_drivers import named, reasons
from servo_preview import grid as near
from short_extension import grid as short
from full_imu import evaluate, CHECKS
from review import BASE, check, rows
import full_imu
from measure import tl

DEV = "verified"


def candidates():
    a = [
        r
        for f in sorted((BASE / "short_extension").glob("batch*.csv"))
        for r in rows(f)
    ]
    check(len(a) == 2880, "short action development cases")
    which = set(near() + list(CHECKS))
    for col in (
        "short_error",
        "error",
        "final_peak",
        "cycle_wz",
        "cycle_psi_dot",
        "cycle_rl_n",
        "drift_after_1500_deg",
    ):
        for direction in (-1, 1):
            s = [v for v in a if direction * float(v["r"]) > 0]
            which.add(named(max(s, key=lambda v: abs(float(v[col])))))
    which.update(named(r) for r in a if r["failed"] == "1")
    return sorted(which)


def make(version):
    cls, mode = version.split("_")
    return type_for(
        {"ready": Ready, "impedance": TimeConstant, "common": Common}[cls], mode
    )


def simulate(job):
    variant, label, k = job
    header = dict(version=variant, label=label)
    try:
        with patch.object(full_imu, "Braked", make(variant)):
            d, p, info = trace(k, label)
        a = evaluate(k, d, p, info)
        return dict(
            **header,
            **{
                f: getattr(p.controller, f, 0)
                for f in (
                    "bounded_bias",
                    "discarded",
                    "early",
                    "corrections",
                    "max_delta",
                    "intersected",
                )
            },
            late_w=max(abs(rates(d)[(p.off + 175) * 40 :])),
            **a,
        )
    except (ValueError, AssertionError, KeyError) as err:
        return dict(
            **header,
            **dict(zip("sign mu r n g m".split(), k)),
            status=repr(err),
            failed=1,
        )


def stage(tag):
    if tag == "focus":
        return candidates()
    if tag == "short":
        return short()
    raise ValueError(tag)


def run(folder, jobs, workers, chunk=240, fn=simulate):
    folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0, len(jobs), chunk):
            batch = list(pool.map(fn, jobs[start : start + chunk]))
            tl.table(
                folder / f"data_{start:06d}.csv", sorted(batch, key=lambda v: -len(v))
            )
            bad = [r for r in batch if r["failed"]]
            print(
                start,
                len(batch),
                len(bad),
                *(
                    round(max((abs(r[f]) for r in batch if f in r), default=-1.0), 6)
                    for f in (
                        "short_error",
                        "error",
                        "cycle_wz",
                        "cycle_psi_dot",
                        "final_peak",
                        "max_delta",
                    )
                ),
                flush=True,
            )
            if bad:
                print(
                    "first",
                    str(
                        {
                            k: bad[0].get(k)
                            for k in "version label sign mu r n g m status pre wheel clips quiet500".split()
                        }
                    )[:300],
                    flush=True,
                )


def data(folder):
    return [r for f in sorted(folder.glob("data_*.csv")) for r in rows(f)]


if __name__ == "__main__":
    tag, dest, workers, *variants = sys.argv[1:]
    run(BASE / dest, list(product(variants, CONDITIONS, stage(tag))), int(workers), 120)
