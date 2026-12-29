"""Raw diagnostic only. Split the contribution of the two body axes to lateral drift."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
import sys
import numpy as np
from core_v03.controller import DT
from support_memory import Centered, inputs
from posture import Reserved
from review import BASE, ROOT, load_trace, check, key, rows, select, RAW_KEY, check_raw
from measure import tl
import pressure_grid as grid
from final_pressure_review import source
from pressure_review import check_requests

METHODS = ("fore", "side", "cycle", "arc")


def memory(method, share, wz, f):
    direct = 1.0 - share
    if method == "none":
        return np.array([direct, direct])
    if method == "fore":
        return np.array([1.0, direct])
    if method == "side":
        return np.array([direct, 1.0])
    if method not in ("arc", "cycle"):
        raise ValueError("unknown memory")
    freq = f if method == "cycle" else abs(wz)
    return np.array([np.exp(-share * DT * freq), direct])


class BodyAxes(Centered):
    method = "none"

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        if self.recovery == "running" and self.motion_ticks:
            self.drift *= memory(self.method, self.share(), wz, f)
            return Reserved._balance(
                self, u, omega, gravity, q, dq, f, wz, theta, blend
            )
        return super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)


def segments(early):
    check(
        early.shape == (960, 4) and np.isfinite(early).all() and early.min() >= 0,
        "coverage",
    )
    out = []
    for label, x in zip(("FL", "FR", "RL", "RR"), early.T, strict=True):
        a = np.convolve(x, np.ones(40) * 0.025, "valid")
        out.append(
            dict(
                wheel=label,
                peak_N=max(x),
                peak_ms=np.argmax(x) * 0.5,
                peak_20ms_N=max(a),
                when_20ms_ms=np.argmax(a) * 0.5,
                impulse_Ns=sum(x) * 0.0005,
                loaded_ms=np.count_nonzero(x) * 0.5,
            )
        )
    return out


def onset():
    out = []
    for v, file in [
        ("Contact", ROOT / "reference/direct.npz"),
        ("Sensed", BASE / "sensed/step_0.9_-1.3_150_2.npz"),
        ("Centered", BASE / "centered/step_0.9_-1.3_150_2.npz"),
    ]:
        d = load_trace(file)
        j = int(d["start"]) * 40
        a = d["normal"][j : j + 960]
        group = segments(a)
        for row in group:
            start = round(2 * row["when_20ms_ms"])
            f = a[start : start + 40]
            row.update(
                {
                    label + "_N": np.mean(x)
                    for label, x in zip(("FL", "FR", "RL", "RR"), f.T, strict=True)
                }
            )
            row.update(
                mean_total_N=f.sum(axis=1).mean(),
                mean_vertical_m_s=d["body"][j + start : j + start + 40, 2].mean(),
            )
            out.append(dict(controller=v, **row))
    return out


def content(group):
    if group == "direct":
        return [k for k in inputs("seam") if k[0] == "step"]
    if group == "exposed":
        return inputs("exposed")
    if group == "quick":
        return [k for k in inputs("neighborhood") if k[4] <= 4]
    if group == "early":
        return inputs("early")
    raise ValueError(group)


def run_case(job):
    name, group, k = job
    cls = type("Axis" + name, (BodyAxes,), {"method": name})
    with patch.object(grid, "RawTurn", cls):
        return dict(rule=name, **grid.one((None, group, k)))


def run(path, workers, labels):
    path.mkdir(parents=True, exist_ok=False)
    tl.table(path / "window.csv", onset())
    with ProcessPoolExecutor(workers) as p:
        for label in labels:
            runs = list(p.map(run_case, product(METHODS, [label], content(label))))
            tl.table(path / (label + ".csv"), sorted(runs, key=lambda r: -len(r)))
            for law in METHODS:
                reported = [r for r in runs if r["rule"] == law]
                good = [r for r in reported if r["status"] == "ok"]
                print(
                    label,
                    law,
                    len(good),
                    "/",
                    len(reported),
                    *[
                        round(np.mean([abs(r[n]) for r in good]), 5)
                        for n in ("peak_xy", "error", "cycle_rl_n")
                    ],
                    flush=True,
                )


def audit(folder):
    expected = onset()
    check(
        rows(folder / "window.csv")
        == [{k: str(v) for k, v in x.items()} for x in expected],
        "contact onset",
    )
    out = []
    for label, ref in [("direct", "seam"), ("exposed", "exposed")]:
        primary = source(BASE / "centered", ref)
        new = rows(folder / (label + ".csv"))
        keys = [(*k[:5], k[-1]) for k in content(label)]
        d = select(new, "rule " + RAW_KEY, [(v, *k) for v, k in product(METHODS, keys)])
        for v in ("none", *METHODS):
            runs = []
            for k in keys:
                k = tuple(map(str, k))
                base = primary[k]
                r = d[(v, *k)] if v != "none" else base
                if v != "none" and r["status"] == "ok":
                    check_raw(r, base, "Axis" + v)
                    check_requests(r)
                runs.append(r)
            good = [r for r in runs if r["status"] == "ok"]
            sums = {}
            for name in ("peak_xy", "error", "cycle_rl_n", "cycle_rl_20n", "cycle_wz"):
                values = [abs(float(r[name])) for r in good]
                sums["mean_" + name] = np.mean(values)
                sums["max_" + name] = max(values)
            out.append(
                dict(
                    label=label,
                    method=v,
                    attempted=len(runs),
                    failed=len(runs) - len(good),
                    **sums,
                )
            )
    return out


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
