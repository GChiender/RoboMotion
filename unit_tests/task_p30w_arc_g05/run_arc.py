"""Closed-loop reversal comparison. No state cloning across different prefixes."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import argparse
import numpy as np
import mujoco as mj

from check_grid import warm
from fixed_cases import cd, tl
from restart_map import yaw
from joined import Joined
from arc import AimPlan, Limited, YAW_CAP, DT
from reverse import yaw_rate, DELAY

SUB = 40
STEP = DT / SUB
TAIL = 75
LAST = 25
MODES = ("joined", "timed", "angle", "shared", "both")


class Recorder:
    """Score each step after integration. Contact force is for the step just taken."""

    def __init__(self, w, ticks):
        self.w = w
        self.floor = w.model.geom("floor").id
        self.wheels = cd.map_geom(w.model)
        self.force = np.empty(6)
        self.body = np.zeros((ticks * SUB, 10))
        self.normal = np.zeros((ticks * SUB, 4))
        self.count = 0
        self.data = []
        self.origin = w.tick
        w.contact_callback = self.sample

    def sample(self, m, d):
        k = self.count
        assert self.w.tick == self.origin + k + 1
        self.body[k, :6] = d.qvel[:6]
        self.body[k, 6:] = d.qpos[3:7]
        for j in range(d.ncon):
            c = d.contact[j]
            if c.efc_address < 0:
                continue
            a, b = c.geom
            assert self.floor in (a, b)
            i = self.wheels[b if a == self.floor else a][0]
            mj.mj_contactForce(m, d, j, self.force)
            self.normal[k, i] += self.force[0]
        self.count += 1

    def tick(self, z, stand=False):
        w = self.w
        c = w.controller
        y, p = yaw(w.data), w.data.qpos[:3].copy()
        gyro, down = w.gyro.copy(), w.down.copy()
        sat = w.saturation.copy()
        u = w.step((0.0, 0.0, z), "stand" if stand else "walk")
        self.data.append(
            (
                z,
                c.command_ref,
                c.velocity[2],
                y,
                p,
                gyro,
                down,
                u,
                c.pre.copy(),
                w.saturation - sat,
            )
        )

    def finish(self):
        assert len(self.data) * SUB == self.count
        keys = "request reference accepted yaw pos gyro down mit pre clips".split()
        return dict(
            zip(keys, map(np.array, zip(*self.data)), strict=True),
            body=self.body[: self.count],
            normal=self.normal[: self.count],
        )


def response(d, i, j):
    """Per-segment physical maxima, including flight and braking."""
    body = d["body"][SUB * i : SUB * j]
    w, x, y, z = body[:, 6:].T
    gy, gz = -2 * (y * z + w * x), 2 * (x * x + y * y) - 1
    euler = abs(-(gy * body[:, 4] + gz * body[:, 5]) / (gy * gy + gz * gz))
    v = abs(body[:, 5])
    f = d["normal"][SUB * i : SUB * j]
    rl = f[:, 2]
    smooth = np.convolve(rl, np.ones(SUB) / SUB, "valid")
    assert np.isfinite(body).all() and np.isfinite(f).all()
    return dict(
        wz=v.max(),
        psi_dot=euler.max(),
        over_ms=(v > YAW_CAP).sum() * 0.5,
        psi_ms=(euler > YAW_CAP).sum() * 0.5,
        rl_n=rl.max(),
        all_n=f.max(),
        rl_20n=smooth.max(),
        rl_ns=rl.sum() * STEP,
        rl_mean=rl.mean(),
        rl_ms=rl.argmax() * 0.5,
        rl_early=rl[:960].max(),
    )


def score(d, n, m, start, off, target):
    y = np.degrees(np.unwrap(d["yaw"]))
    seg = y[start:] - y[start]
    end = np.median(seg[-LAST:])
    req = d["request"]
    a = d["accepted"]
    assert (
        np.all(req[off:] == 0)
        and np.all(req[: start - 1] == req[0])
        and req[start - 1] == 0
    )
    assert len(req) - off == TAIL and np.max(abs(req)) <= YAW_CAP
    assert np.allclose(
        a,
        np.r_[0.0, a[:-1]] + np.clip(d["reference"] - np.r_[0.0, a[:-1]], -0.1, 0.1),
        atol=1e-12,
        rtol=0.0,
    )
    assert (abs(d["mit"][:, 12:, 1]) <= 15).all()
    quiet = d["body"][off * SUB :, :6]
    speed, omega = (np.linalg.norm(x, axis=1) for x in np.split(quiet, 2, axis=1))
    moving = np.flatnonzero((speed >= 0.03) | (omega >= 0.06))
    last = moving[-1] + 1 if moving.size else 0
    dist = np.linalg.norm(d["pos"][start:, :2] - d["pos"][start, :2], axis=1)
    result = dict(
        first_s=(start - 1) * DT,
        first_deg=y[start - 1] - y[0],
        first_request_deg=np.degrees(n * DT * req[0]),
        initial_wz=d["body"][SUB * start - 1, 5],
        v0=a[start - 1],
        active_s=(off - start) * DT,
        deadline_deg=seg[m] if m < len(seg) else None,
        release_deg=seg[off - start],
        end_deg=end,
        target_deg=np.degrees(target),
        error=end - np.degrees(target),
        tail_deg=end - seg[off - start],
        accepted_deg=np.degrees(DT * a[start:].sum()),
        ref_deg=np.degrees(DT * d["reference"][start:].sum()),
        settle_s=(off - start) * DT + last * STEP,
        zero_s=np.flatnonzero(abs(a[off:]) < 1e-8)[0] * DT + (off - start) * DT,
        quiet500=int(last <= (TAIL - LAST) * SUB),
        max_last_v=speed[-1000:].max(),
        max_last_omega=omega[-1000:].max(),
        clips=d["clips"].sum(),
        pre=(abs(d["pre"]) >= 15).sum(),
        wheel=(abs(d["mit"][:, 12:, 1]) >= 15).sum(),
        max_xy=dist.max(),
        end_xy=np.median(dist[-LAST:]),
    )
    for tag, i, j in [("first_", 0, start), ("", start, len(y)), ("cycle_", 0, len(y))]:
        result.update({tag + k: v for k, v in response(d, i, j).items()})
    return result


def simulate(job):
    out, mode, mu, r, n, m = job
    assert mode in MODES
    original = mode in ("shared", "joined")
    cls = Joined if original else Limited
    if mu in (0.6, 0.8):
        # Intermediate friction only in the separate hold-out. Same floor,
        # priority, wheel IDs, integrator and impratio as cd.physical.
        from fixed_cases import World, ZERO

        w = cd.physical(World(controller=cls()), 0.7)
        w.model.geom_friction[list(cd.map_geom(w.model)), 0] = mu
        for _ in range(65):
            w.step(ZERO, "stand")
    else:
        w = warm(mu, [], cls)
    target = -r * DT * m
    plan = AimPlan(target)
    rec = Recorder(w, plan.timeout + TAIL + n * 4 + 1)
    for _ in range(n):
        rec.tick(r)
    if mode == "both":
        # A waypoint at the first release. Keep the single zero and reverse
        # immediately, with no stand or plant reset between the two arcs.
        rates = [yaw_rate(x[5], x[6]) for x in rec.data]
        total = sum(rates)
        while len(rec.data) < 4 * n:
            end = yaw_rate(w.gyro, w.down)
            psi = DT * (total - 0.5 * rates[0] + 0.5 * end) + DELAY * (end - rates[0])
            if np.sign(r) * psi >= abs(r) * n * DT:
                break
            total += end
            rec.tick(r)
        assert len(rec.data) < 4 * n
    rec.tick(0.0)
    start = len(rec.data)
    if mode == "shared":
        # Same physical state, outstanding actuator queue and sensor history.
        ctrl = Limited()
        ctrl.__dict__.update(vars(w.controller))
        w.controller = ctrl
    if mode in ("timed", "joined"):
        for _ in range(m):
            rec.tick(-r)
        status = "deadline"
    else:
        while u := plan.next(w.gyro, w.down):
            rec.tick(u)
        status = plan.status
    off = len(rec.data)
    for _ in range(TAIL):
        rec.tick(0.0, True)
    d = rec.finish()
    name = ""
    if out:
        name = f"{mode}_{mu}_{r}_{n}_{m}.npz"
        np.savez_compressed(out / name, **d, start=start, off=off, target=target)
    return dict(
        mode=mode,
        mu=mu,
        r=r,
        n=n,
        m=m,
        status=status,
        record=name,
        **score(d, n, m, start, off, target),
    )


def matrix(key):
    if key == "cases":
        return product(MODES, [0.5, 0.7, 0.9], [-1.3, 1.3], [150], [25, 50, 150])
    if key == "phase":
        return product(
            ["angle"], [0.5, 0.7, 0.9], [-1.3, 1.3], range(150, 174), [50, 150]
        )
    if key == "base":
        return product(
            ["joined"], [0.5, 0.7, 0.9], [-1.3, 1.3], range(150, 174), [50, 150]
        )
    if key == "check":
        return product(
            ["angle", "both"],
            [0.6, 0.8],
            [-1.3, 1.3],
            [149, 159, 174],
            [24, 26, 49, 51, 75, 100, 125, 175, 200],
        )
    if key == "short":
        return product(["angle"], [0.9], [-1.3, 1.3], [150], [75, 100, 125, 175, 200])
    if key == "main":
        return product(MODES, [0.9], [-1.3, 1.3], [150], [50])
    raise ValueError(key)


def run(key, path, workers):
    path.mkdir(exist_ok=False, parents=True)
    save = path if key in ("cases", "main") else None
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(simulate, [(save, *k) for k in matrix(key)]))
    tl.table(path / "scores.csv", rows)
    for mode in MODES:
        a = [d for d in rows if d["mode"] == mode]
        if a:
            print(
                mode,
                len(a),
                "maxima",
                {
                    k: round(float(max(abs(d[k]) for d in a)), 4)
                    for k in [
                        "cycle_wz",
                        "cycle_psi_dot",
                        "error",
                        "rl_n",
                        "cycle_rl_n",
                        "all_n",
                        "max_xy",
                        "clips",
                        "pre",
                        "wheel",
                    ]
                },
                "quiet",
                sum(d["quiet500"] for d in a),
                "within2",
                sum(abs(d["error"]) <= 2 for d in a),
            )
            for d in a:
                if d["mu"] == 0.9 and d["n"] == 150 and d["m"] == 50:
                    print(
                        d["r"],
                        *[
                            round(float(d[k]), 4)
                            for k in [
                                "active_s",
                                "settle_s",
                                "end_deg",
                                "error",
                                "wz",
                                "rl_n",
                                "rl_20n",
                                "cycle_rl_n",
                                "cycle_rl_20n",
                                "max_xy",
                            ]
                        ],
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key")
    p.add_argument("path", type=Path)
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    run(args.key, args.path, args.workers)
