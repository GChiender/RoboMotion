"""Isolate joint and wheel corrections for a simulated pure turn under delayed gyro feedback."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
from collections import defaultdict
import numpy as np
from core_v03.controller import DT, FORE, YAW_CAP
from core_v03.settling import hip_reference
from reverse import yaw_rate
from peak_brake import project_wheels, PREVIEW, CORRECTION
from heading_total import Braked
import full_imu
from driver_witness import CONDITIONS, CRITICAL, trace
from review import BASE, rows, check
from measure import tl


def change(rate):
    return FORE * (rate * DT * 0.3015 / 0.447)


def advance(direction, previous, current, steps):
    if previous is None or not direction:
        return 0.0
    rise = direction * (current - previous)
    aligned = direction * current
    projected = np.where(
        (rise > 0) & (aligned > 0), aligned + (PREVIEW / DT + steps) * rise, 0.0
    )
    return float(direction * min(CORRECTION, max(0.0, max(projected) - YAW_CAP)))


class HipPreview(Braked):
    actuators = "hip"
    steps = 1

    def reset(self):
        super().reset()
        self.history = None
        self.projected = 0
        self.max_offset = 0.0
        self.history_steps = []

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        current = np.array([omega[2], yaw_rate(omega, gravity)])
        if self.braking and mode == "walk" and command[2]:
            rate = advance(np.sign(command[2]), self.history, current, self.steps)
            if rate:
                old = u[:4, 0].copy()
                if self.actuators in ("hip", "both", "reverse"):
                    u[:4, 0] += change(-rate if self.actuators == "reverse" else rate)
                    u[:4, 0] = hip_reference(u[:4], q[:4], dq[:4])
                if self.actuators in ("wheel", "both"):
                    u[12:, 1] = project_wheels(u[12:, 1], rate)
                self.projected += 1
                self.max_offset = max(self.max_offset, float(max(abs(old - u[:4, 0]))))
                self.history_steps.append((tuple(self.history), tuple(current), rate))
        self.history = current
        return u


def make(who, n):
    class Device(HipPreview):
        steps = n
        actuators = who

    return Device


def simulate(item):
    label, k, who, steps = item
    try:
        with patch.object(full_imu, "Braked", make(who, steps)):
            d, p, info = trace(k, label)
        a = full_imu.evaluate(k, d, p, info)
        return dict(
            label=label,
            feedback=who,
            ahead=steps,
            corrections=p.controller.projected,
            max_delta_q=p.controller.max_offset,
            **a,
        )
    except (ValueError, AssertionError, KeyError) as err:
        return dict(
            label=label,
            feedback=who,
            ahead=steps,
            **dict(zip("sign mu r n g m".split(), k)),
            failed=1,
            status=repr(err),
        )


def batch(pairs, name, jobs=6):
    with ProcessPoolExecutor(jobs) as pool:
        a = list(pool.map(simulate, pairs))
    tl.table(BASE / name, sorted(a, key=lambda r: -len(r)))
    by = defaultdict(list)
    for r in a:
        by[(r["feedback"], r["ahead"])].append(r)
    for key, data in by.items():
        print(
            key,
            len(data),
            sum(x["failed"] for x in data),
            *(
                round(max((abs(r[f]) for r in data if f in r), default=0), 6)
                for f in (
                    "cycle_psi_dot",
                    "error",
                    "short_error",
                    "max_xy",
                    "cycle_rl_20n",
                    "max_delta_q",
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    batch(
        product(CONDITIONS, [CRITICAL], ["hip", "both", "wheel", "reverse"], [0, 1]),
        "hip-preview.csv",
    )
