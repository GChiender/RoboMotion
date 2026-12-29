"""Actuator delay sensitivity of the frozen candidates. No fitting and no sensor-clock changes."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import product
import sys
from hashlib import sha256
import numpy as np
from preflight import Observed, World, contract, bind, frozen
from review import check, BASE, ROOT, rows, compare, close
from measure import tl
from time_band import trial, problem
from settled_spin import paired
import independent

FAMILY = ("hip_late", "thigh_late", "calf_late", "wheel_late")
CONDITIONS = ("nominal", "hip_early", *FAMILY, "all_late", "all_4ms")


def delays(label):
    if label not in CONDITIONS:
        raise ValueError("unknown latency")
    a = np.repeat([4.0, 0.0, 0.0, 0.0], 4)
    if label == "hip_early":
        a[:4] -= 1
    if label in FAMILY:
        j = FAMILY.index(label)
        a[4 * j : 4 * j + 4] += 1
    if label == "all_late":
        a += 1.0
    if label == "all_4ms":
        a += 4.0
    return a


def jobs():
    return list(zip(frozen(), rows(BASE / "preflight/mid.csv"), strict=True))


def delayed(parent, label):
    ms = delays(label)

    class Shift(parent):
        def __init__(self, **kw):
            super().__init__(delays_ms=ms, **kw)
            np.testing.assert_array_equal(self.delay * 0.5, ms)

    return Shift


def paired_mid(arg):
    label, ((i, c, mu), base) = arg
    seq = contract.rep.plan(c)[0]
    Observed.frames = len(seq) + 65
    Observed.taps = []
    check(
        sha256(contract.source(c).tobytes()).hexdigest() == base["raw_sha"],
        "source change",
    )
    seed = dict(
        label=label,
        case=i,
        mu=mu,
        raw_sha=base["raw_sha"],
        block=base["block"],
        history=c["history"],
        rate=c["rate"],
        n=c["n"],
        gap=c["gap"],
    )
    with bind():
        contract.design.World = delayed(Observed, label)
        try:
            r, trace = contract.run_ref(seq, c, mu, False)
        except (ValueError, FloatingPointError, AssertionError) as e:
            return dict(**seed, status=repr(e), issue=1)
        (a,) = Observed.taps
        check(a.tick == 40 * Observed.frames, "incomplete observation")
        np.testing.assert_array_equal(a.refs[:, 0], np.r_[np.zeros(65), seq])
        close(a.refs[:, 0], a.refs[:, 1], "accepted command")
        u = a.samples
        check(np.isfinite(u).all(), "body values")
        w, x, y, z = u[:, 6:].T
        ny, nz = 2 * (y * z + w * x), 1.0 - 2 * (x * x + y * y)
        psi = abs((ny * u[:, 4] + nz * u[:, 5]) / (ny * ny + nz * nz))
        v, s = [
            np.linalg.norm(y, axis=1).max() for y in np.split(u[-1000:, :6], 2, axis=1)
        ]
        quiet = int(v < 0.03 and s < 0.06)
        rate = max(psi.max(), abs(u[:, 5]).max())
        same = int(sha256(u.tobytes()).hexdigest() == base["physical_sha"])
        check(
            r["steps"] == int(base["steps"])
            and r["active"] == 18
            and r["width"] == 271
            and r["area_deg"] == float(base["area_deg"]),
            "contract",
        )
        if label == "nominal":
            check(
                same and r["error_deg"] == float(base["error_deg"]), "nominal mismatch"
            )
        issue = int(
            bool(r["clips"] or a.boundary or r["limits"] or not quiet or rate > 1.3)
        )
        return dict(
            **seed,
            status="ok" if not issue else "limit_or_motion",
            issue=issue,
            taps_equal=same,
            control_steps=r["steps"],
            pre=a.boundary,
            clips=r["clips"],
            wheel=r["limits"],
            quiet=quiet,
            peak_rate=rate,
            angle_deg=r["error_deg"],
            base_deg=float(base["error_deg"]),
            delta_deg=r["error_deg"] - float(base["error_deg"]),
            delta_cost=r["total"] - float(base["total"]),
            physical_sha=sha256(u.tobytes()).hexdigest(),
        )


def spin_cases():
    return [
        ("both", mu, r, n, m)
        for mu, r, n, m in product((0.5, 0.7, 0.9), (-1.3, 1.3), (150, 161), (50,))
    ] + [("angle", mu, r, 150, 175) for mu, r in product((0.5, 0.7, 0.9), (-1.3, 1.3))]


def paired_spin(arg):
    label, k = arg
    old = independent.World
    try:
        independent.World = delayed(World, label)
        r = trial(k, *paired())
        return dict(label=label, issue=int(problem(r)), **r)
    finally:
        independent.World = old


def run(dest, n, labels):
    dest.mkdir(parents=True, exist_ok=False)
    cases = jobs()
    with ProcessPoolExecutor(n) as pool:
        for label in labels:
            for stage, fn, source in [
                ("spin", paired_spin, spin_cases()),
                ("mid", paired_mid, cases),
            ]:
                rr = list(pool.map(fn, [(label, c) for c in source]))
                tl.table(
                    dest / (stage + "_" + label + ".csv"),
                    sorted(rr, key=lambda r: -len(r)),
                )
                valid = [x for x in rr if "delta_deg" in x or "error" in x]
                print(
                    stage,
                    label,
                    len(rr),
                    len(valid),
                    "flagged",
                    sum(r["issue"] for r in rr),
                    "max deg" if stage == "spin" else "max changed deg",
                    max(
                        (abs(r.get("delta_deg", r.get("error"))) for r in valid),
                        default=None,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:] or CONDITIONS)
