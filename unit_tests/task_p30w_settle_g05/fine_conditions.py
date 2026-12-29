"""Stress tests for the 200 Hz route estimator. No training or physical probes."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np
import independent
import route_conditions as rc
from delay_check import CONDITIONS, delayed
from review import (
    ROOT,
    BASE,
    check,
    rows,
    key,
    close,
    finite,
    fingerprint,
    select,
    load_trace,
)
from net_review import ID, coherent
from full_imu import CHECKS, motion, evaluate, tl, score, inertial
from route_probe import measure, prefix


def verify_imu(r):
    coherent(r)
    fingerprint(r["packet_hash"])
    first, last, restart, imu, bias, release, total, final = finite(
        r,
        "first_s active_s restart_yaw integrated_deg fine_onset release_deg imu_release fine_release",
    )
    finite(r, "sparse_onset sparse_release")
    check(
        int(r["frames"]) == 4 * (int(r["g"]) + round((first + last) / 0.02)),
        "packet count",
    )
    close([restart + bias, release + final], [imu, total], "imu values")


def inputs(name):
    if name == "site":
        return rc.jobs(name)
    if name == "driver":
        return list(product(CONDITIONS, CHECKS))
    raise ValueError(name)


def apply(item):
    label, k = item
    time = label in CONDITIONS
    origin = dict(label=label, **dict(zip(ID.split(), k, strict=True)))
    cls = delayed(independent.World, label) if time else independent.World
    try:
        with patch.object(independent, "World", cls):
            d, p, info = motion(k, site=None if time else label)
        row = evaluate(k, d, p, info)
        row.setdefault("hit", "")
        row.setdefault("clearance_m", "")
        row["failed"] = int(
            bool(row["failed"] or row["hit"] or (not time and row["clearance_m"] < 0))
        )
        return dict(label=label, **row)
    except (KeyError, ValueError, AssertionError) as exc:
        return dict(**origin, status=repr(exc), failed=1)


def trace(item):
    folder, k = item
    d, p, info = motion(k, 500)
    with (folder / ("_".join(map(str, k)) + ".npz")).open("xb") as f:
        np.savez_compressed(f, **d)
    return measure(k, d)


def run(folder, n):
    folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(n) as pool:
        for tag in ("driver", "site"):
            a = list(pool.map(apply, inputs(tag)))
            tl.table(folder / f"{tag}.csv", sorted(a, key=lambda r: -len(r)))
            print(
                tag,
                len(a),
                sum(r["failed"] for r in a),
                max(abs(r["error"]) for r in a if "error" in r),
                flush=True,
            )
        a = list(pool.map(trace, [(folder, k) for k in CHECKS]))
        tl.table(folder / "late.csv", a)
        print("late", len(a), max(abs(r["error_500"]) for r in a), flush=True)


def checks(folder=BASE / "fine_conditions"):
    ref = select(rows(BASE / "fine_probe/focus_0000.csv"), ID, CHECKS)
    for r in ref.values():
        verify_imu(r)
    for tag in ("driver", "site"):
        for r in rows(folder / f"{tag}.csv"):
            check(r["failed"] == "0", ("condition failed", tag, key(r, ID)))
            verify_imu(r)
    with patch.object(rc, "CASES", CHECKS):
        env = rc.verify(folder, ref)
    late = select(rows(folder / "late.csv"), ID, CHECKS)
    steps = 0
    frames = 0
    for key0, k in zip(CHECKS, ref.keys(), strict=True):
        r = ref[k]
        d = load_trace(folder / ("_".join(k) + ".npz"))
        param = (int(k[0]), float(k[1]), float(k[2]), int(k[3]), int(k[4]), int(k[5]))
        s, mu, z, n, g, m = param
        check(tuple(map(str, key0)) == k, "order")
        result = measure(param, d)
        check({u: str(v) for u, v in result.items()} == late[k], "tail reconstruction")
        j, o, a = (int(d[name]) for name in ("start", "off", "waypoint"))
        first = n * z * 0.02
        last = m * z * s * 0.02
        sensed = np.radians(float(r["integrated_deg"]))
        plan = SimpleNamespace(
            start=j,
            off=o,
            waypoint=a,
            r=z,
            first=first,
            second=last,
            nominal=first + last - sensed,
            sensed=sensed,
            integrated=np.radians(float(r["imu_release"])),
            plan=SimpleNamespace(angle=np.radians(float(r["imu_release"])) - sensed),
        )
        short = prefix(d, o + 200)
        check(sha256(short["mit"].tobytes()).hexdigest() == r["mit_hash"], "MIT hash")
        for name, value in {**score(short, plan), **inertial(d, plan)}.items():
            if isinstance(value, str):
                check(r[name] == value, ("digest", name))
            else:
                close(float(r[name]), value, ("trace", name))
        steps += len(d["body"])
        frames += len(d["packet"])
    a = list(late.values())
    env["late"] = dict(
        count=len(a),
        steps=steps,
        frames=frames,
        quiet=sum(int(r["quiet_500"]) for r in a),
        max_error=max(abs(float(r["error_500"])) for r in a),
        max_drift=max(abs(float(r["delta_4_10"])) for r in a),
    )
    return env


if __name__ == "__main__":
    if sys.argv[1] == "check":
        print(checks())
    else:
        run(ROOT / sys.argv[1], int(sys.argv[2]))
