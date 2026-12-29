"""Constrain a second damping term using just two delayed gyro readings. No learned state."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
import numpy as np
import independent, full_imu
from last_window import Local, Gate
from delay_check import CONDITIONS, delayed
from idle_imu import TRIALS
from stand_guard import row, problems
from core_v03.controller import SIDE, TRACK, ROLL, DT
from reverse import DELAY
from settle import ROOM
from review import BASE, check, rows
from joint_guard import data
from guard_review import detail
from measure import tl

RULES = ("lower", "harmonic", "center", "clock", "one_side")


def value(a, b, label):
    if label not in RULES or not np.isfinite((a, b)).all():
        raise ValueError("input")
    if a * b <= 0:
        return 0.0
    x, y = abs(a), abs(b)
    u = (x + y) * 0.5
    if label == "lower":
        t = min(x, y)
    elif label == "harmonic":
        t = 2 * x * y / (x + y)
    elif label == "center":
        t = min(u, 2 * x, 2 * y)
    elif label == "clock":
        t = min(u, y + abs(a - b) * DELAY / DT)
    elif label == "one_side":
        t = min(u, 2 * y)
    return np.copysign(t, b)


class LimitedPair(Local):
    def reset(self):
        super().reset()
        self.previous_w = None
        self.active_updates = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if (
            mode == "stand"
            and not any(command)
            and self.weight
            and self.previous_w is not None
        ):
            w = value(self.previous_w, omega[2], self.method)
            x = u[12:, 1]
            if w != omega[2] and max(abs(x)) < ROOM - 1.0e-9:
                delta = SIDE * TRACK * ROLL * (w - omega[2]) * 6.0 * self.weight
                if max(abs(x + delta)) <= ROOM:
                    x += delta
                    self.active_updates += 1
        self.previous_w = omega[2]
        return u


def model(method):
    if method not in RULES:
        raise ValueError(method)
    return type("ConstrainedPair", (LimitedPair,), dict(method=method))


def run(job):
    method, label, k = job
    with (
        patch.object(full_imu, "Braked", model(method)),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        return full_imu.motion(k, tail=500, route=Gate)


def simulate(job):
    return row(job, *run(job))


def verify(a):
    check(len(a) == len(TRIALS) * len(CONDITIONS) * len(RULES), "count")
    ref = detail(data(BASE / "bound_focus"))
    for mode in RULES:
        group = detail([r for r in a if r["version"] == mode])
        check(set(group) == set(product(CONDITIONS, TRIALS)), "grid")
        for k, v in group.items():
            check(
                all(
                    v[f] == ref[k][f]
                    for f in (
                        "initial_mit",
                        "packet_hash",
                        "release_deg",
                        "first_s",
                        "active_s",
                        "request_sha",
                    )
                ),
                "changed entrance",
            )
            problems(v)
        print(
            mode,
            sum(int(r["extended_failed"]) for r in group.values()),
            *(
                round(max(abs(float(r[f])) for r in group.values()), 6)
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
    with ProcessPoolExecutor(8) as pool:
        a = list(pool.map(simulate, product(RULES, CONDITIONS, TRIALS)))
    f = BASE / "pair_rule.csv"
    tl.table(f, a)
    verify(rows(f))
