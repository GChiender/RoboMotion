"""Development sensitivity. No random draw, reward, actor, gradients or choice of action per plant."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
import sys
import numpy as np
from delay_check import CONDITIONS, delays
from preflight import World, Overlay, contract, patterns
from measure import ROOT, rows, tl
from review import BASE, check, close, key, select, finite

PAIR = "case mode window"


def assess(values):
    """values are (base error, plus error, minus error). One sign must work everywhere."""
    x = np.array(values, float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("missing values")
    v = abs(x[:, 0, None]) - abs(x[:, 1:])
    p, m = v.min(axis=0)
    return dict(
        positive=int(p > 0),
        negative=int(m > 0),
        any=int(max(p, m) > 0),
        gain_deg=max(p, m),
    )


def scheduled(label):
    # Eliminate axes mathematically incapable of improving across all environments:
    # the original three conditions are included in every subsequent comparison.
    targets = defaultdict(list)
    for r in rows(BASE / "preflight/across_mu.csv"):
        if r["same_sign_improves_all"] == "1":
            targets[r["case"]].append((r["mode"], r["window"]))
    origins = {}
    for r in rows(BASE / "preflight/coupled.csv"):
        origins[key(r, "case mu mode window")] = r
    out = []
    for r in rows(BASE / f"delays/mid_{label}.csv"):
        i, mu = key(r, "case mu")
        if i in targets:
            check(r["issue"] == "0", "unfit baseline")
            out.append((label, r, [origins[i, mu, m, w] for m, w in targets[i]]))
    return out


def continuation(w0, seq, plan):
    w = deepcopy(w0)
    yaw = []
    origin = w.tick
    a = np.empty((93 * 40, 10))

    def observe(m, d):
        t = w.tick - origin - 1
        a[t, :6] = d.qvel[:6]
        a[t, 6:] = d.qpos[3:7]

    w.contact_callback = observe
    wheel = pre = 0
    for j, z in enumerate(seq):
        yaw.append(contract.design.yaw(w.data))
        if j < 18:
            w.controller.request(plan[j])
        u = w.step((0.0, 0.0, z))
        pre += int(np.sum(abs(w.controller.pre) >= 15.0))
        wheel += int(np.sum(abs(u[12:, 1]) >= 15.0))
        if j >= 18:
            check(z == 0 and not w.controller.delta.any(), "leaked action")
    w.contact_callback = None
    check(w.tick == origin + 3720 and np.isfinite(a).all(), "short evaluation")
    final = np.degrees(np.median(np.unwrap(yaw)[-25:] - yaw[0]))
    q, x, y, z = a[:, 6:].T
    ny, nz = 2 * (y * z + q * x), 1 - 2 * (x * x + y * y)
    psi = abs((ny * a[:, 4] + nz * a[:, 5]) / (ny**2 + nz**2))
    v, om = np.split(a[-1000:, :6], 2, axis=1)
    rate = max(abs(a[:, 5]).max(), psi.max())
    quiet = (
        np.linalg.norm(v, axis=1).max() < 0.03
        and np.linalg.norm(om, axis=1).max() < 0.06
    )
    bad = int(bool(pre or wheel or w.saturation.any() or not quiet or rate > 1.3))
    return dict(
        final=final,
        pre=pre,
        wheel=wheel,
        clips=int(w.saturation.sum()),
        quiet=int(quiet),
        rate=rate,
        issue=bad,
    )


def check_one(job):
    label, r, targets = job
    i, mu = key(r, "case mu")
    c = contract.PLAN[int(i)]
    raw = contract.source(c)
    seq = contract.shape(raw)
    w = contract.design.cd.physical(World(delays_ms=delays(label)), float(mu))
    w.controller = Overlay(w.joint_range, enabled=True)
    w.reset()
    for _ in range(65):
        w.step(contract.design.ZERO, "stand")
    for z in seq[:-93]:
        u = w.step((0.0, 0.0, z))
        check(
            np.max(abs(u[12:, 1])) < 15.0
            and not w.saturation.any()
            and max(abs(w.controller.pre)) < 15,
            "unexpected prefix",
        )
    zero = continuation(w, seq[-93:], np.zeros((18, 16)))
    goal = np.degrees(contract.REFERENCE) * np.sign(c["rate"])
    check(zero["issue"] == 0, "invalid reference")
    close(zero["final"] - goal, float(r["angle_deg"]), "mismatched paired baseline")
    tests = patterns.schedules(np.sign(c["rate"]))
    results = []
    for item in targets:
        m, win = key(item, "mode window")
        common = dict(
            label=label,
            case=i,
            mu=mu,
            mode=m,
            window=win,
            reference=zero["final"],
            goal=goal,
            source_equal=int(label == "nominal"),
        )
        bad = 0
        for name, sign in [("minus", -1), ("plus", 1)]:
            test = continuation(w, seq[-93:], tests[m, win, sign])
            if label == "nominal":
                close(
                    test["final"],
                    float(item[name + "_final"]),
                    "different fixed perturbation",
                )
            bad = max(bad, test["issue"])
            common.update({name + "_" + k: v for k, v in test.items()})
        results.append(dict(**common, issue=bad))
    return results


def run(path, workers, labels):
    path.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for label in labels:
            jobs = scheduled(label)
            data = []
            for i, r in enumerate(pool.map(check_one, jobs), 1):
                data.extend(r)
                if i % 150 == 0:
                    print(label, i, len(data), flush=True)
            tl.table(path / (label + ".csv"), data)
            print(label, len(data), sum(r["issue"] for r in data), "flags", flush=True)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:] or CONDITIONS)
