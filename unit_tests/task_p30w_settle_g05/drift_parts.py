"""Project displacements onto each replay's peak excursion. No modification of controllers or references."""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from itertools import product
from collections import Counter
import sys
import numpy as np
from review import ROOT, BASE, FIR, check, select, close, key, RAW_KEY, rows
from measure import straight, tl, sim, schedule, Contact
from support_memory import Centered, inputs
from final_pressure_review import source
from hashlib import sha256

LABELS = ("Contact", "Centered")
PHASES = ("early", "moving", "release")


def split(pos, yaw, j, k):
    check(
        len(pos) == len(yaw)
        and 0 <= j < j + 24 < k < len(pos)
        and np.isfinite(pos).all()
        and np.isfinite(yaw).all(),
        "position history",
    )
    v = pos[j:, :2] - pos[j, :2]
    d = np.linalg.norm(v, axis=1)
    i = np.argmax(d)
    maximum = d[i]
    c, s = np.cos(yaw[j]), np.sin(yaw[j])
    x, y = v[i] @ np.array([[c, -s], [s, c]])
    norm = v[i] / maximum if maximum else np.zeros(2)
    stage = PHASES[0 if i <= 24 else 1 if i <= k - j else 2]
    r = dict(peak=maximum, peak_phase=stage, peak_time_s=i * 0.02, peak_x=x, peak_y=y)
    for name, lo, hi in zip(
        PHASES, (0, 24, k - j), (24, k - j, len(d) - 1), strict=True
    ):
        a = v[min(i, hi)] - v[min(i, lo)]
        r[name + "_share"] = a @ norm
        r[name + "_peak"] = d[lo : hi + 1].max()
        r[name + "_travel"] = np.linalg.norm(
            np.diff(v[lo : hi + 1], axis=0), axis=1
        ).sum()
        r[name + "_net"] = np.linalg.norm(v[hi] - v[lo])
    return r


def one(job):
    name, condition = job
    keep = {}

    class Record(sim.Recorder):
        def finish(self):
            x = super().finish()
            keep.update(x)
            return x

    c = condition
    a, b, _ = schedule(c[0], *c[2:])
    with patch.object(sim, "Recorder", Record):
        r = straight(c, globals()[name])
    v = np.r_[a, b]
    check(
        np.array_equal(v, keep["request"]) and np.array_equal(v, keep["reference"]),
        "raw request",
    )
    last = np.flatnonzero(v)[-1] + 1
    result = split(keep["pos"], keep["yaw"], len(a), last)
    return dict(
        controller=name,
        **dict(zip(RAW_KEY.split(), key(r, RAW_KEY), strict=True)),
        cmd_sha=sha256(v.tobytes()).hexdigest(),
        accepted_sha=sha256(keep["accepted"].tobytes()).hexdigest(),
        gain_sha=sha256(keep["mit"][:, :, 3:].tobytes()).hexdigest(),
        tail=len(v) - last,
        error=r["error"],
        **result,
    )


def verify_data(r, ref):
    check(key(ref, RAW_KEY) == key(r, RAW_KEY), "different inputs")
    for x in ("cmd_sha", "accepted_sha", "gain_sha", "error"):
        check(ref[x] == r[x], ("changed motion", x))
    peak = float(r["peak"])
    close(peak, float(ref["peak_xy"]), "peak excursion")
    close(peak, np.hypot(float(r["peak_x"]), float(r["peak_y"])), "frame rotation")
    close(peak, sum(float(r[x + "_share"]) for x in PHASES), "signed decomposition")
    close(peak, max(float(r[x + "_peak"]) for x in PHASES), "phase maxima")
    check(r["peak_phase"] in PHASES and int(r["tail"]) > 0, "wrong phase or tail")
    for n in PHASES:
        l, net, share = [float(r[n + "_" + x]) for x in ("travel", "net", "share")]
        check(0.0 <= net <= l + 1.0e-10 and abs(share) <= l + 1.0e-10, "path bounds")


def summarize(data):
    result = []
    for label, shape in product(LABELS, ("step", "smooth")):
        part = [r for r in data if r["controller"] == label and r["shape"] == shape]
        for lo, hi in [(1, 45), (1, 4), (5, 12), (13, 18), (19, 45)]:
            item = [r for r in part if lo <= int(r["pause"]) <= hi]
            counts = Counter(r["peak_phase"] for r in item)
            check(len(item) == 3 * (hi - lo + 1), "missing pause")
            keys = ["peak"] + [
                n + "_" + metric
                for n in PHASES
                for metric in ("share", "peak", "travel", "net")
            ]
            result.append(
                dict(
                    controller=label,
                    shape=shape,
                    lo=lo,
                    hi=hi,
                    count=len(item),
                    **{n + "_count": counts[n] for n in PHASES},
                    **{
                        measure: np.mean([float(r[measure]) for r in item])
                        for measure in keys
                    },
                )
            )
    return result


def verify(path):
    data = rows(path / "geometry.csv")
    plan = [(*k[:5], k[-1]) for k in inputs("seam")]
    select(data, "controller " + RAW_KEY, [(l, *k) for l, k in product(LABELS, plan)])
    all_cases = {
        "Contact": select(rows(FIR / "prior.csv"), RAW_KEY, plan),
        "Centered": source(BASE / "centered", "seam"),
    }
    for r in data:
        verify_data(r, all_cases[r["controller"]][key(r, RAW_KEY)])
    return summarize(data)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        a = list(pool.map(one, product(LABELS, inputs("seam"))))
    tl.table(folder / "geometry.csv", a)
    result = verify(folder)
    tl.table(folder / "means.csv", result)
    for r in result:
        if r["hi"] == 45 and r["lo"] == 1:
            print(
                r["controller"],
                r["shape"],
                r["count"],
                *[r[k + "_count"] for k in PHASES],
                *[round(100 * r[k + "_share"], 3) for k in PHASES],
                flush=True,
            )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]))
