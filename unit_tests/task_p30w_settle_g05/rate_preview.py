"""Simulated delayed heading-rate guard, triggered independently of the target slowdown."""

from itertools import product
import sys
import numpy as np
from govern import (
    Common,
    DT,
    YAW_CAP,
    STEP,
    DELAY,
    actual_hip_delay,
    hip_reference,
    yaw_rate,
    position_change,
    OPTIONS,
    batch,
    grid,
    CONDITIONS,
    TOUCH,
    BASE,
)


def response(direction, prev, current, braking, horizon):
    if prev is None or not direction:
        return 0.0
    speed = direction * current
    increase = direction * (current - prev)
    active = (speed > 0.0) & (increase > 0.0)
    if not braking:
        active &= speed > YAW_CAP - 2 * STEP
    ahead = speed + increase * ((DELAY + actual_hip_delay + horizon) / DT)
    return float(
        direction * min(2 * STEP, max(0.0, max(np.where(active, ahead, 0.0)) - YAW_CAP))
    )


class Ready(Common):
    using_servo = False

    def reset(self):
        super().reset()
        self.prior = None
        self.corrections = 0
        self.max_delta = 0.0
        self.intersected = 0
        self.early = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        current = np.array([omega[2], yaw_rate(omega, gravity)])
        if mode == "walk" and command[2]:
            horizon = (
                float(np.mean(u[:4, 4] / u[:4, 3])) if self.using_servo else 2 * DT
            )
            rate = response(
                np.sign(command[2]), self.prior, current, self.braking, horizon
            )
            if rate:
                old = u[:4, 0].copy()
                u[:4, 0] += position_change(rate, u[:4, 3], u[:4, 4])
                safe = hip_reference(u[:4], q[:4], dq[:4])
                self.intersected += int(not np.array_equal(u[:4, 0], safe))
                u[:4, 0] = safe
                self.corrections += 1
                self.early += int(not self.braking)
                self.max_delta = max(self.max_delta, float(max(abs(safe - old))))
        self.prior = current
        return u


class TimeConstant(Ready):
    using_servo = True


if __name__ == "__main__":
    OPTIONS.update(ready=Ready, impedance=TimeConstant)
    name = sys.argv[1]
    if name == "first":
        items = [TOUCH, *[k for k in grid() if k[2] > 0 and k[3] == 178]]
    elif name == "near":
        items = grid()
    else:
        raise ValueError(name)
    batch(
        BASE / ("rate-" + name + ".csv"), product(sys.argv[2:], CONDITIONS, items), 18
    )
