"""Compare the same velocity damping during outward travel and return. No heading reference."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
import numpy as np
import independent, full_imu
from last_window import Local, Gate
from delay_check import CONDITIONS, delayed
from stand_guard import row, problems
from idle_imu import TRIALS
from pair_rule import value
from rest_damping import agree
from core_v03.controller import SIDE, TRACK, ROLL, DT
from settle import ROOM
from measure import tl
from review import BASE, check, rows
from guard_review import detail
from joint_guard import data

EXPERIMENTS = ("average", "both", "away", "away_mean", "outer", "inner")
CASES = (*TRIALS, (1, 0.9, 1.3, 181, 20, 22), (1, 0.9, -1.3, 181, 20, 38))


class Return:
    def __init__(self, method):
        if method not in EXPERIMENTS:
            raise ValueError(method)
        self.method = method
        self.traveled = 0.0
        self.last = None
        self.returning = False

    def push(self, b, prior=None):
        if not np.isfinite(b):
            raise ValueError("nonfinite")
        a = self.last
        if a is not None:
            self.traveled += 0.5 * DT * (a + b)
        else:
            a = prior
        self.last = b
        self.returning = self.traveled * b < 0
        if a is None:
            return b
        average = agree(a, b)
        if self.method == "average":
            return average
        if self.method == "both":
            return value(a, b, "clock")
        if self.method in ("away", "away_mean"):
            if self.returning:
                return 0.0
            return average if self.method == "away_mean" else value(a, b, "clock")
        if (self.method == "inner") == self.returning:
            return average
        return np.copysign(min(abs(b), abs(average)), b)


class Damping(Local):
    def reset(self):
        super().reset()
        self.brake_tracker = Return(self.method)
        self.last_turn_gyro = None
        self.active_updates = 0
        self.return_samples = []

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if mode == "stand" and not any(command) and self.weight:
            w = self.brake_tracker.push(omega[2], self.last_turn_gyro)
            x = u[12:, 1]
            if w != omega[2] and max(abs(x)) < ROOM - 1.0e-9:
                delta = SIDE * TRACK * ROLL * (w - omega[2]) * 6.0 * self.weight
                if max(abs(x + delta)) <= ROOM:
                    x += delta
                    self.active_updates += 1
                else:
                    w = omega[2]
            else:
                w = omega[2]
            check(w * omega[2] >= 0, "direction reversed")
            self.return_samples.append(
                (self.brake_tracker.traveled, omega[2], w, self.brake_tracker.returning)
            )
        elif mode != "stand":
            self.brake_tracker = Return(self.method)
            self.return_samples = []
        self.last_turn_gyro = omega[2]
        return u


def model(label):
    if label not in EXPERIMENTS:
        raise ValueError(label)
    return type("ReleaseDamper", (Damping,), dict(method=label))


def run(job):
    version, label, k = job
    with (
        patch.object(full_imu, "Braked", model(version)),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        return full_imu.motion(k, tail=500, route=Gate)


def move(job):
    d, p, info = run(job)
    z = row(job, d, p, info)
    phase, w, q, state = np.asarray(p.controller.return_samples).T
    gear = np.sign(w)
    check((w * q >= 0).all() and (q[w == 0] == 0).all(), "nonzero rest")
    return dict(
        **z,
        outside_steps=sum(state == 0),
        inward_steps=sum(state == 1),
        changes=int((gear[1:] * gear[:-1] < 0).sum()),
        post_peak=max(abs(phase)),
        integrated=phase[-1],
    )


def verify(a):
    check(len(a) == len(EXPERIMENTS) * 48, "wrong size")
    ref = detail(data(BASE / "bound_short"))
    ref.update(detail(data(BASE / "bound_focus")))
    for m in EXPERIMENTS:
        g = detail([r for r in a if r["version"] == m])
        check(set(g) == set(product(CONDITIONS, CASES)), "wrong grid")
        for k, r in g.items():
            check(
                all(
                    ref[k][f] == r[f]
                    for f in (
                        "initial_mit",
                        "packet_hash",
                        "request_sha",
                        "release_deg",
                    )
                ),
                "changed prefix",
            )
            problems(r)
        print(
            m,
            sum(int(r["extended_failed"]) for r in g.values()),
            *(
                round(max(abs(float(r[f])) for r in g.values()), 6)
                for f in (
                    "short_error",
                    "error",
                    "late_error",
                    "late_last_ms",
                    "tail_travel",
                    "tail_load",
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as pool:
        a = list(pool.map(move, product(EXPERIMENTS, CONDITIONS, CASES)))
    f = BASE / "turning_back.csv"
    tl.table(f, a)
    verify(rows(f))
