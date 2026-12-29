"""Explicit two-part angle instructions. A zero command gap is not a physical stand."""

import sys, numpy as np
from measure import ROOT, tl, sim
from independent import setup
from fused import Combined
from time_band import Plan, problem
from reverse import yaw_rate, DELAY
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from core_v03.controller import DT
from fixed_cases import schedule


def execute(k, cls, plan=Plan, out=None):
    style, mu, r, n, g, m = k
    info = {}
    tail = 200
    target = r * DT * m
    first = r * DT * n
    with setup(info, None, tail):
        w = sim.warm(mu, [], cls)
        controller = plan(target)
        rec = sim.Recorder(w, 4 * n + g + controller.timeout + tail)
        for _ in range(n):
            rec.tick(r)
        if style == "waypoint":
            rates = [yaw_rate(x[5], x[6]) for x in rec.data]
            total = sum(rates)
            while len(rec.data) < 4 * n:
                end = yaw_rate(w.gyro, w.down)
                heading = DT * (total - 0.5 * rates[0] + 0.5 * end) + DELAY * (
                    end - rates[0]
                )
                if heading * np.sign(r) >= abs(first):
                    break
                total += end
                rec.tick(r)
            assert len(rec.data) < 4 * n
        else:
            assert style == "fixed"
        for _ in range(g):
            rec.tick(0.0)
        j = len(rec.data)
        while z := controller.next(w.gyro, w.down):
            rec.tick(z)
        off = len(rec.data)
        for _ in range(tail):
            rec.tick(0.0, True)
        d = rec.finish()
    u = d["accepted"]
    np.testing.assert_allclose(
        u,
        np.r_[0.0, u[:-1]] + np.clip(d["reference"] - np.r_[0.0, u[:-1]], -0.1, 0.1),
        atol=1.0e-12,
        rtol=0.0,
    )
    assert np.all(d["request"][j - g : j] == 0) and np.all(d["request"][off:] == 0)
    assert np.all(np.sign(d["request"][j:off]) == np.sign(target))
    y = np.degrees(np.unwrap(d["yaw"]))
    s = off + 75
    result = dict(
        status=controller.status,
        first_s=(j - g) * DT,
        active_s=(off - j) * DT,
        first_error=y[j - g] - y[0] - np.degrees(first),
        pause_deg=y[j] - y[j - g],
        target=np.degrees(target),
        off_deg=y[off] - y[j],
        short_error=np.median(y[s - 25 : s]) - y[j] - np.degrees(target),
        error=np.median(y[-25:]) - y[j] - np.degrees(target),
        post=np.median(y[-25:]) - y[off],
        pre=(abs(d["pre"]) >= 15.0).sum(),
        wheel=(abs(d["mit"][:, 12:, 1]) >= 15.0).sum(),
        clips=d["clips"].sum(),
        max_xy=np.linalg.norm(d["pos"][j:, :2] - d["pos"][j, :2], axis=1).max(),
        **{"cycle_" + k: v for k, v in sim.response(d, 0, len(y)).items()},
        **sim.response(d, j, len(y)),
    )
    for key, end in [("short_quiet", s), ("quiet500", len(y))]:
        v, om = np.split(d["body"][(end - 25) * 40 : end * 40, :6], 2, axis=1)
        result[key] = int(
            np.linalg.norm(v, axis=1).max() < 0.03
            and np.linalg.norm(om, axis=1).max() < 0.06
        )
    if out:
        np.savez_compressed(
            out / ("_".join(map(str, k)) + ".npz"), **d, start=j, off=off, target=target
        )
    return {**info, **result}


def job(k, cls=Combined):
    r = dict(zip("style mu r n g m".split(), k, strict=True))
    try:
        r.update(execute(k, cls))
    except (ValueError, AssertionError, KeyError) as e:
        r["status"] = repr(e)
    return dict(issue=int(problem(r)), **r)


def cases(name):
    if name == "fast":
        return list(
            product(
                ["fixed", "waypoint"],
                [0.5, 0.7, 0.9],
                [-1.3, 1.3],
                [150],
                [1, 2, 3, 4, 5, 7, 13, 25, 45],
                [150],
            )
        )
    if name == "all":
        return list(
            product(
                ["fixed", "waypoint"],
                [0.5, 0.7, 0.9],
                [-1.3, 1.3],
                [150],
                range(1, 46),
                [150],
            )
        )
    if name == "phase":
        return list(
            product(
                ["fixed", "waypoint"],
                [0.9],
                [-1.3, 1.3],
                range(151, 174),
                [2, 3],
                [150],
            )
        )
    raise KeyError(name)


def run(dst, selected, fn, cpus):
    with ProcessPoolExecutor(cpus) as p:
        rr = list(p.map(fn, cases(selected)))
    tl.table(dst, sorted(rr, key=lambda q: q["status"] != "released"))
    full = [r for r in rr if r["status"] == "released"]
    print(
        selected,
        len(rr),
        len(full),
        sum(r["issue"] for r in rr),
        *[
            max(abs(r[k]) for r in full)
            for k in (
                "short_error",
                "error",
                "cycle_wz",
                "cycle_psi_dot",
                "cycle_rl_n",
                "cycle_rl_20n",
                "max_xy",
                "clips",
                "wheel",
                "pre",
            )
        ],
        flush=True,
    )


if __name__ == "__main__":
    Combined.formula = "time"
    run(ROOT / sys.argv[1], sys.argv[2], job, int(sys.argv[3]))
