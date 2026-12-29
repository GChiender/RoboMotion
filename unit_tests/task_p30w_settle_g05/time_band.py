"""Archived spin and 4 s extended checks. Inspect exactly which joint reached the limiter."""

from itertools import product
from concurrent.futures import ProcessPoolExecutor
from measure import ROOT, tl, rows, sim, Profile, Plan, angle
from independent import setup, matrix
from suite import keys
import sys, numpy as np


def scenarios(g):
    if g == "sweep":
        return product(["angle"], [0.5, 0.7, 0.9], [-1.3, 1.3], [150], range(10, 211))
    if g == "joints":
        return product(
            ["angle", "both"],
            [0.5, 0.7, 0.9],
            [-1.3, 1.3],
            [147, 160, 171],
            range(39, 47),
        )
    if g == "new":
        return product(
            ["angle", "both"],
            [0.52, 0.61, 0.69, 0.78, 0.88],
            [-1.3, 1.3],
            [139, 163, 181],
            [15, 22, 31, 44, 53, 65, 81, 103, 131, 156, 192, 227],
        )
    if g == "independent":
        return matrix(g)
    if g == "initial":
        return [
            (r["mode"], float(r["mu"]), float(r["r"]), int(r["n"]), int(r["m"]))
            for r in rows(ROOT / "verified/challenge/independent.csv")
            if int(r["clips"])
        ]
    return keys(g)


def trial(key, cls=Profile, plan=Plan, tail=200, path=None):
    info = {}
    with setup(info, None, tail):
        old = sim.Recorder

        class Audit(old):
            def finish(self):
                d = super().finish()
                off = len(d["request"]) - tail
                idx = np.flatnonzero(d["clips"].sum(axis=1))
                short = off + 75
                u = d["body"][(short - 25) * 40 : short * 40, :6]
                v, w = [np.linalg.norm(x, axis=1).max() for x in np.split(u, 2, axis=1)]
                y = np.degrees(np.unwrap(d["yaw"]))
                z = y[-25:]
                info.update(
                    hit=" ".join(np.array(self.w.names)[d["clips"].sum(axis=0) > 0]),
                    first=int(idx[0]) - off if len(idx) else None,
                    last=int(idx[-1]) - off if len(idx) else None,
                    short_quiet=int(v < 0.03 and w < 0.06),
                    short_v=v,
                    short_om=w,
                    short_range=np.ptp(y[short - 25 : short]),
                    late_swing=np.max(abs(y[short:] - np.median(z)))
                    if tail > 75
                    else 0.0,
                    torque_peak=np.max(abs(d["mit"][:, 12:, 1])),
                    pre_wheel_peak=np.max(abs(d["pre"])),
                )
                return d

        sim.Recorder = Audit
        try:
            r = angle(key, cls, plan, path)
        except (ValueError, AssertionError, KeyError) as e:
            return {
                **dict(zip("mode mu r n m".split(), key, strict=True)),
                "status": repr(e),
            }
    return dict(**r, **info, short_error=r["error"] - info["drift_after_1500_deg"])


def problem(r):
    return (
        r["status"] != "released"
        or max(abs(r["error"]), abs(r["short_error"])) > 2
        or not r["quiet500"]
        or not r["short_quiet"]
        or max(r["cycle_wz"], r["cycle_psi_dot"]) > 1.3
        or bool(r["clips"] or r["wheel"] or r["pre"])
    )


def defaults(job):
    g, key = job
    return dict(group=g, **trial(key))


def run(dest, groups, count=12, fn=defaults):
    dest.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(count) as pool:
        for g in groups:
            rr = []
            for i, a in enumerate(pool.map(fn, [(g, k) for k in scenarios(g)]), 1):
                rr.append(a)
                if i % 250 == 0:
                    print(g, i, flush=True)
            tl.table(
                dest / (g + ".csv"), sorted(rr, key=lambda r: r["status"] != "released")
            )
            good = [r for r in rr if r["status"] == "released"]
            print(
                g,
                len(rr),
                len(good),
                sum(problem(r) for r in rr),
                "err-short err-long drift clips-count joint-names max speed",
                *[
                    max(abs(r[k]) for r in good)
                    for k in ("short_error", "error", "drift_after_1500_deg")
                ],
                sum(bool(r["clips"]) for r in good),
                set(r["hit"] for r in good),
                max(max(r["cycle_psi_dot"], r["cycle_wz"]) for r in good),
                flush=True,
            )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], sys.argv[3:], int(sys.argv[2]))
