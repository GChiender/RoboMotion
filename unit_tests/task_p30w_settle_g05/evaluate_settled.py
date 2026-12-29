"""Paired command timing, scene sweep and extra same-direction starts. No learned model."""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from hashlib import sha256
import numpy as np
from measure import ROOT, tl, sim, angle
from independent import matrix, setup
from time_band import problem, trial, scenarios
from same_plan import execute, cases
from settled_spin import paired


def repeat(q):
    # Unlike the candidate-only sweep, joined has no budget or forecast.
    # Score the identical 4 s post window for all five policies.
    dest, key = q
    old = sim.TAIL
    sim.TAIL = 200
    try:
        d = angle(key, *paired(), out=dest)
    except (AssertionError, ValueError, KeyError) as e:
        return {**dict(zip("mode mu r n m".split(), key)), "status": repr(e)}
    finally:
        sim.TAIL = old
    with np.load(dest / d["record"], allow_pickle=False) as f:
        j = int(f["start"])
        off = int(f["off"])
        y = np.degrees(np.unwrap(f["yaw"]))
        snap = off + 75
        vel, gyro = np.split(f["body"][(snap - 25) * 40 : snap * 40, :6], 2, axis=1)
        short_speed, short_rate = [np.linalg.norm(a, axis=1).max() for a in (vel, gyro)]
        d.update(
            short_quiet=int(short_speed < 0.03 and short_rate < 0.06),
            short_error=np.median(y[snap - 25 : snap]) - y[j] - d["target_deg"],
            pre_peak=abs(f["pre"]).max(),
            wheel_peak=abs(f["mit"][:, 12:, 1]).max(),
            first_error=d["first_deg"] - d["first_request_deg"],
            gap_deg=y[j] - y[j - 1],
            at_deadline_error=d["deadline_deg"] - d["target_deg"],
            cmd_sha=sha256(f["request"].tobytes()).hexdigest(),
        )
    return d


def layout(key):
    info = {"site": key[5]}
    with setup(info, key[5], 200):
        out = angle(key[:5], *paired())
    return dict(**info, **out)


def prolonged(key):
    return trial(key, *paired(), tail=500)


def wide_same(k):
    r = dict(zip("style mu r n g m".split(), k, strict=True))
    try:
        r.update(execute(k, *paired()))
    except (ValueError, AssertionError, KeyError) as e:
        r["status"] = repr(e)
    return dict(issue=int(problem(r)), **r)


def group(name):
    if name == "samples":
        return list(sim.matrix("main")) + [
            ("angle", 0.9, 1.3, 150, 175),
            ("angle", 0.9, 1.3, 150, 108),
            ("angle", 0.9, 1.3, 150, 174),
            ("both", 0.5, -1.3, 161, 50),
        ]
    if name == "compare":
        return (
            list(sim.matrix("cases"))
            + [("angle", 0.9, 1.3, 150, m) for m in (75, 108, 174, 175, 208, 209)]
            + [("both", 0.5, -1.3, 161, 50), ("angle", 0.9, 1.3, 167, 233)]
        )
    if name == "extended":
        return (
            list(matrix("long"))
            + [
                ("angle", 0.9, 1.3, 150, m)
                for m in (17, 23, 24, 108, 109, 174, 208, 209)
            ]
            + [("angle", 0.9, 1.3, 167, 233)]
        )
    if name == "extra_same":
        return list(
            product(["fixed"], [0.9], [-1.3], range(151, 174), range(5, 46), [150])
        )
    if name == "sites":
        return matrix("sites")
    if name == "initial":
        return list(scenarios(name))
    raise KeyError(name)


def run(path, workers, names):
    path.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for label in names:
            keys = group(label)
            if label in ("samples", "compare"):
                rr = list(pool.map(repeat, [(path, k) for k in keys]))
                for mode in sim.MODES:
                    s = [v for v in rr if v["mode"] == mode]
                    ok = [v for v in s if v.get("record")]
                    print(
                        label,
                        mode,
                        len(ok),
                        "/",
                        len(s),
                        "peak errors",
                        *[
                            round(max(abs(r[k]) for r in ok), 4)
                            for k in (
                                "short_error",
                                "error",
                                "cycle_wz",
                                "cycle_psi_dot",
                                "clips",
                                "wheel",
                                "pre",
                            )
                        ]
                        if ok
                        else [],
                        flush=True,
                    )
            else:
                f = {
                    "sites": layout,
                    "extended": prolonged,
                    "extra_same": wide_same,
                    "initial": prolonged,
                }[label]
                rr = list(pool.map(f, keys))
                print(
                    label,
                    len(rr),
                    "issues",
                    sum(problem(a) for a in rr)
                    if label != "sites"
                    else sum(bool(a["hit"]) or a["clearance_m"] <= 0 for a in rr),
                    flush=True,
                )
            tl.table(path / f"{label}.csv", sorted(rr, key=lambda r: -len(r)))


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
