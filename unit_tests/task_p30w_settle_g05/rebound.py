"""Ablations on the measured sign of post-release yaw. Simulation only."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
from hashlib import sha256
import numpy as np
import full_imu, independent
from last_window import Gate, Local, LocalMean
from rest_damping import agree, RIGHT, LIMIT
from settle import ROOM
from core_v03.controller import SIDE, TRACK, ROLL
from delay_check import CONDITIONS, delayed
from route_probe import measure
from audit_transients import score
from review import BASE, check
from measure import tl

SLOW = (1, 0.9, -1.3, 163, 1, 38)
VARIANTS = ("first", "second", "bound", "return")


class Oscillation:
    def __init__(self):
        self.phase = 0
        self.direction = 0

    def push(self, w):
        if not np.isfinite(w):
            raise ValueError("invalid angular speed")
        if w:
            now = np.sign(w)
            if now * self.direction < 0:
                self.phase += 1
            self.direction = now
        return self.phase


def update(mode, previous, current, phase):
    if mode not in VARIANTS:
        raise ValueError(mode)
    if (
        previous is None
        or (mode == "first" and phase > 0)
        or (mode == "second" and phase > 1)
        or (mode == "return" and phase != 1)
    ):
        return current
    out = agree(previous, current)
    return np.sign(current) * min(abs(out), abs(current)) if mode == "bound" else out


class Slow(Local):
    policy = "second"

    def reset(self):
        super().reset()
        self.cross = Oscillation()
        self.previous_w = None
        self.active_updates = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        rate = omega[2]
        if mode == "stand" and not any(command) and self.weight:
            phase = self.cross.push(rate)
            x = u[12:, 1]
            if max(abs(x)) < ROOM - 1.0e-9:
                w = update(self.policy, self.previous_w, rate, phase)
                if w != rate:
                    increment = SIDE * TRACK * ROLL * (w - rate) * 6.0 * self.weight
                    if max(abs(x + increment)) <= ROOM:
                        x += increment
                        self.active_updates += 1
        else:
            self.cross = Oscillation()
        self.previous_w = rate
        return u


def controller(label):
    if label == "local":
        return LocalMean
    if label == "solo":
        return Local
    if label not in VARIANTS:
        raise ValueError(label)
    return type("Candidate", (Slow,), dict(policy=label))


def motion(job, steps=500):
    name, k, label = job
    with (
        patch.object(full_imu, "Braked", controller(name)),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        return full_imu.motion(k, tail=steps, route=Gate)


def record(job):
    name, k, label = job
    d, p, info = motion(job)
    a = full_imu.evaluate(k, d, p, info)
    x = measure(k, d)
    u = score(d)
    result = dict(version=name, label=label, **a)
    result.update(
        initial_mit=sha256(d["mit"][: p.off].tobytes()).hexdigest(),
        active_changes=getattr(p.controller, "active_updates", 0),
        last_moving_ms=x["last_active_ms"],
        v15=x["v_75"],
        w15=x["omega_75"],
        drift=x["delta_4_10"],
        err10=x["error_500"],
        late=x["quiet_500"],
        swing=u["travel_after"],
        peak_after=d["normal"][40 * p.off :].max(),
        failed10=int(not x["quiet_500"] or abs(x["error_500"]) > 2),
    )
    return result


def review(a):
    keys = {(r["label"], r["r"], r["n"], r["g"], r["m"]) for r in a}
    check(len(keys) == 24 and len(a) == (len(VARIANTS) + 2) * 24, "ablation count")
    for k in keys:
        q = {
            r["initial_mit"]
            for r in a
            if k == (r["label"], r["r"], r["n"], r["g"], r["m"])
        }
        check(len(q) == 1, "different initial motion")
    for mode in ("solo", "local", *VARIANTS):
        g = [r for r in a if r["version"] == mode]
        print(
            mode,
            len(g),
            sum(int(r["failed"]) or int(r["failed10"]) for r in g),
            *(
                round(max(abs(float(r[f])) for r in g), 5)
                for f in (
                    "error",
                    "err10",
                    "last_moving_ms",
                    "v15",
                    "w15",
                    "swing",
                    "peak_after",
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as pool:
        a = list(
            pool.map(
                record,
                product(("solo", "local", *VARIANTS), [RIGHT, LIMIT, SLOW], CONDITIONS),
            )
        )
    tl.table(BASE / "rebound.csv", a)
    review(a)
