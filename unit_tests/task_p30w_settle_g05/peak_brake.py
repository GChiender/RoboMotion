"""Delayed, simulated IMU only. Small symmetric wheel-rate change during braking."""

from unittest.mock import patch
import numpy as np
from core_v03.controller import SIDE, TRACK, ROLL, DT, YAW_CAP
from reverse import WHEEL_LIMIT, yaw_rate, SLEW, DELAY
from heading_total import Braked
import full_imu

PREVIEW = DELAY + DT + 0.004
CORRECTION = DT * SLEW


def adjustment(direction, previous, current, gain):
    if previous is None or not direction:
        return 0.0
    rise = direction * (current - previous)
    aligned = direction * current
    projected = np.where(
        (rise > 0) & (aligned > 0), aligned + (PREVIEW / DT) * rise, 0.0
    )
    return float(direction * min(CORRECTION, gain * max(0.0, max(projected) - YAW_CAP)))


def project_wheels(v, rate):
    if (
        v.shape != (4,)
        or not np.isfinite(v).all()
        or not np.isfinite(rate)
        or abs(v).max() >= WHEEL_LIMIT
    ):
        raise ValueError("wheel input")
    if not rate:
        return v
    s = SIDE * np.sign(rate)
    room = max(0.0, min(WHEEL_LIMIT - s * v) - 1.0e-9)
    return v + s * min(room, abs(rate) * TRACK * ROLL)


class LookAhead(Braked):
    gain = 1.0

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
            rate = adjustment(np.sign(command[2]), self.history, current, self.gain)
            if rate:
                old = u[12:, 1].copy()
                u[12:, 1] = project_wheels(old, rate)
                self.projected += 1
                self.max_offset = max(self.max_offset, float(max(abs(old - u[12:, 1]))))
                self.history_steps.append((tuple(self.history), tuple(current), rate))
        self.history = current
        return u


def make(gain):
    class Device(LookAhead):
        pass

    Device.gain = gain
    return Device


def trace(label, k, gain):
    from driver_witness import trace as record

    with patch.object(full_imu, "Braked", make(gain)):
        return record(k, label)


def simulate(item):
    label, k, gain = item
    try:
        d, p, info = trace(label, k, gain)
        a = full_imu.evaluate(k, d, p, info)
        return dict(
            label=label,
            gain=gain,
            corrections=p.controller.projected,
            max_correction=p.controller.max_offset,
            **a,
        )
    except (ValueError, AssertionError, KeyError) as err:
        return dict(
            label=label,
            gain=gain,
            **dict(zip("sign mu r n g m".split(), k)),
            failed=1,
            status=repr(err),
        )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product
    from measure import tl
    from review import BASE
    from driver_witness import CRITICAL, CONDITIONS

    with ProcessPoolExecutor(6) as pool:
        a = list(pool.map(simulate, product(CONDITIONS, [CRITICAL], [1.0, 3.0])))
    tl.table(BASE / "peak-pilot.csv", sorted(a, key=lambda r: -len(r)))
    for r in a:
        print(
            *(
                round(r[k], 5) if isinstance(r.get(k), float) else r.get(k)
                for k in "label gain failed corrections max_correction cycle_wz cycle_psi_dot error status".split()
            )
        )
