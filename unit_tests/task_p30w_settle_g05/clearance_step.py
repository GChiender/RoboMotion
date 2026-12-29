"""Deterministic anti-phase/constant motion fixtures at the G05 zero-request boundary."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from hashlib import sha256
import argparse
import numpy as np
import mujoco as mj
from review import check, close, load_trace, rows, BASE
from measure import tl
from preflight import frozen, contract, Overlay, World, LIMIT, patterns
from forward_only import PARAM
from projection_law import review as law
import objective

MODE = [("zero", 0, 0), *product(("hold", "switch"), (1, 2), (-1, 1))]
DEST = BASE / "projection"
METRICS = "goal final peak_error peak_xy tilt pre wheel clips quiet peak_rate issue longitudinal lateral yaw variation trajectory terminal stop_cost reset total discounted_return".split()
FLAGS = {"pre", "wheel", "clips", "quiet", "issue"}


def plans(rate):
    check(abs(rate) == 0.36 and patterns.SCALE == PARAM["sigma"], "amplitude")
    src = patterns.schedules(np.sign(rate))
    result = {MODE[0]: np.zeros((18, 16))}
    for name, n, sign in MODE[1:]:
        p = n * src["combined", "all", sign]
        if name == "switch":
            p[::2] *= -1
        result[name, n, sign] = p
    return result


def project(x):
    check(x.shape == (18, 16) and np.isfinite(x).all(), "raw shape")
    state = np.zeros_like(x)
    hits = np.zeros_like(x, dtype=bool)
    prev = np.zeros(16)
    c = PARAM["slew_fraction"]
    for i, y in enumerate(np.tanh(x)):
        change = y - prev
        hits[i] = abs(change) > c + 1.0e-12
        prev = prev + np.clip(change, -c, c)
        state[i] = prev
    return state, hits


class Instrumented(World):
    sink = None

    def step(self, command, mode="walk"):
        if self.sink is None:
            return super().step(command, mode)
        i = (self.tick - self.origin) // 40
        callback = self.contact_callback
        if 16 <= i <= 18:

            def physical(m, d):
                callback(m, d)
                ix = self.tick - self.origin - 17 * 40
                if ix >= 0:
                    self.sink("substep", ix, m, d, self.vi)

            self.contact_callback = physical
        try:
            u = super().step(command, mode)
            self.sink("command", i, self.controller.delta, u, None)
            return u
        finally:
            self.contact_callback = callback


def branch(w, seq, action):
    mu = w.condition
    contact = contract.design.cd.map_geom(w.model)
    floor = w.model.geom("floor").id
    buf = np.empty(6)
    tau = np.full((81, 16), np.nan)
    loads = np.full((81, 4), np.nan)
    delta = np.full((93, 16), np.nan)
    targets = np.full_like(delta, np.nan)
    indices = np.arange(16)
    cols = (indices >= 12).astype(int)

    def capture(tag, i, a, b, axes):
        if tag == "command":
            check(0 <= i < 93 and np.isnan(delta[i, 0]), "command clock")
            delta[i] = a
            targets[i] = b[indices, cols]
            return
        m, d = a, b
        check(0 <= i <= 80 and np.isnan(tau[i, 0]), "physics clock")
        tau[i] = d.qfrc_actuator[axes]
        loads[i].fill(0.0)
        for h in range(d.ncon):
            c = d.contact[h]
            if c.efc_address < 0:
                continue
            g1, g2 = c.geom
            geom = g2 if g1 == floor else g1
            check(
                floor in (g1, g2)
                and geom in contact
                and c.dim == 3
                and c.friction[0] == c.friction[1] == mu
                and abs(c.frame[2]) == 1.0,
                "contact",
            )
            mj.mj_contactForce(m, d, h, buf)
            check(buf[0] >= 0, "normal force")
            loads[i, contact[geom][0]] += buf[0]

    w.sink = capture
    try:
        # The function is shared by deepcopy. Only the clone advances physics.
        report = objective.run_motion(w, seq, action)
    finally:
        w.sink = None
    check(w.tick == w.origin and set(report) == set(METRICS), "shared dynamics")
    return dict(
        tau=tau,
        loads=loads,
        delta=delta,
        targets=targets,
        score=np.array([report[k] for k in METRICS]),
    )


def jobs():
    mid = rows(BASE / "preflight/mid.csv")
    positions = {
        (r["case"], r["mu"], r["sign"]): r
        for r in rows(BASE / "objective/runs.csv")
        if r["mode"] == "combined" and r["window"] == "all"
    }
    high = {
        r["case"]: r
        for r in rows(BASE / "preflight/sensitivity.csv")
        if r["mode"] == "combined" and r["window"] == "all" and r["multiplier"] == "2"
    }
    check(len(positions) == 1200 and len(high) == 200, "cross-check coverage")
    result = []
    for (i, c, mu), r in zip(frozen(), mid, strict=True):
        check(
            i == int(r["case"])
            and float(r["mu"]) == mu
            and sha256(contract.source(c).tobytes()).hexdigest() == r["raw_sha"],
            "profile pairing",
        )
        refs = {s: positions[str(i), str(mu), str(s)] for s in (-1, 1)}
        result.append((i, c, mu, r, refs, high[str(i)] if mu == 0.7 else None))
    return result


def path(job, dest):
    i, c, mu, *_ = job
    return dest / f"input_{i:03d}_{mu}.npz"


def prefixed(job):
    i, c, mu, *_ = job
    seq = contract.shape(contract.source(c))
    w = contract.design.cd.physical(Instrumented(), mu)
    w.condition = mu
    w.controller = Overlay(w.joint_range, enabled=True)
    w.reset()
    for _ in range(65):
        w.step(contract.design.ZERO, "stand")
    for z in seq[:-93]:
        u = w.step((0.0, 0.0, z))
        check(
            not w.saturation.any()
            and max(abs(u[12:, 1])) < 15
            and max(abs(w.controller.pre)) < 15,
            "changed prefix",
        )
    w.origin = w.tick
    check(w.period == 40 and not w.controller.delta.any(), "incomplete prehistory")
    return w, seq[-93:]


def execute(item):
    job, dest = item
    w, seq = prefixed(job)
    result = [branch(w, seq, x) for x in plans(job[1]["rate"]).values()]
    a = {k: np.stack([r[k] for r in result]) for k in result[0]}
    a["bounds"] = w.joint_range.copy()
    b = rebuild(job, a)
    with path(job, dest).open("xb") as f:
        np.savez_compressed(f, **a)
    return sum(r["issue"] for r in b)


def measure(d):
    vals = {}
    change = abs(np.diff(d["tau"], axis=0))
    for field, start in (("before", 0), ("after", 40)):
        region = slice(start, start + 40)
        dy = change[region]
        loads = d["loads"][start + 1 : start + 41]
        torque = abs(d["tau"][start + 1 : start + 41])
        j, axis = np.unravel_index(np.argmax(dy), dy.shape)
        vals.update(
            {
                field + "_" + k: v
                for k, v in dict(
                    max_torque=float(torque.max()),
                    jump=float(dy.max()),
                    axis=int(axis),
                    step=int(j),
                    load=float(loads.max()),
                    load_mean=float(loads.mean(axis=0).max()),
                    rl_mean=float(loads[:, 2].mean()),
                    rl_peak=float(loads[:, 2].max()),
                ).items()
            }
        )
    return vals


def rebuild(job, z):
    i, c, mu, ref, old, high = job
    required = dict(
        tau=(9, 81, 16),
        loads=(9, 81, 4),
        delta=(9, 93, 16),
        targets=(9, 93, 16),
        score=(9, len(METRICS)),
        bounds=(12, 2),
    )
    check(
        set(z) == set(required)
        and all(
            z[k].shape == f and np.isfinite(z[k]).all() for k, f in required.items()
        )
        and np.all(z["loads"] >= 0),
        "missing samples",
    )
    lo, hi = np.r_[z["bounds"][:, 0], [-15.0] * 4], np.r_[z["bounds"][:, 1], [15.0] * 4]
    result = []
    for j, ((name, n, sign), action) in enumerate(plans(c["rate"]).items()):
        z1 = {k: z[k][j] for k in required if k != "bounds"}
        sc = dict(zip(METRICS, z1["score"], strict=True))
        for f in FLAGS:
            check(int(sc[f]) == sc[f] and sc[f] >= 0, "counter")
            sc[f] = int(sc[f])
        check(
            sc["quiet"] in (0, 1)
            and sc["issue"]
            == int(
                bool(
                    sc["pre"]
                    or sc["wheel"]
                    or sc["clips"]
                    or not sc["quiet"]
                    or sc["peak_rate"] > 1.3
                )
            ),
            "issue",
        )
        a = z1["delta"]
        desired, hits = project(action)
        check(
            not np.any(a[18:])
            and np.all((lo <= z1["targets"]) & (z1["targets"] <= hi)),
            "reset or bounds",
        )
        close(a[:18] / LIMIT, desired, "projection")
        close(sc["reset"], 0.1 * np.mean((a[17] / LIMIT) ** 2), "reset price")
        close(
            sc["variation"],
            0.1
            * np.sum(
                np.mean(
                    (np.diff(a[:18], axis=0, prepend=np.zeros((1, 16))) / LIMIT) ** 2,
                    axis=1,
                )
            ),
            "variation price",
        )
        if name == "zero":
            for field in (
                "total",
                "reset",
                "discounted_return",
                "terminal",
                "trajectory",
            ):
                close(sc[field], float(ref[field]), "baseline cost")
            close(sc["final"], float(ref["final_deg"]), "baseline endpoint")
        if name == "hold" and n == 1:
            for field in METRICS:
                close(sc[field], float(old[sign][field]), "one sigma " + field)
        if name == "hold" and n == 2 and high is not None:
            key = "plus_" if sign == 1 else "minus_"
            for f, q in (("final", "final"), ("tilt", "tilt_deg"), ("peak_xy", "xy")):
                close(sc[f], float(high[key + q]), "two sigma " + f)
        result.append(
            dict(
                case=i,
                mu=mu,
                rate=c["rate"],
                history=c["history"],
                gap=c["gap"],
                mode=name,
                n=n,
                sign=sign,
                rate_limited=int(hits.sum()),
                reset_above=int((abs(a[17] / LIMIT) > 0.25 + 1e-12).sum()),
                reset_peak=float(max(abs(a[17] / LIMIT))),
                residual_sha=sha256(a.tobytes()).hexdigest(),
                **measure(z1),
                **sc,
            )
        )
    return result


def readback(job, dest):
    return rebuild(job, load_trace(path(job, dest)))


def run(workers):
    plan = jobs()
    DEST.mkdir(exist_ok=False)
    tl.table(DEST / "law.csv", law())
    failures = 0
    with ProcessPoolExecutor(workers) as p:
        for i, n in enumerate(p.map(execute, [(j, DEST) for j in plan]), 1):
            failures += n
            if i % 25 == 0:
                print(i, "of", len(plan), "issues", failures, flush=True)
    print("done", len(plan) * len(MODE), failures)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--workers", type=int, required=True, choices=range(1, 31))
    run(p.parse_args().workers)
