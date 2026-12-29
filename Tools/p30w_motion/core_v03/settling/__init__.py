"""V0.3.5. Analytic slow-spin feedback, with hip reference bounds on settling."""

import math
import numpy as np

from ..controller import FORE, DT, YAW_CAP, LOW
from ..braking import Controller as Braking
from ..phase_feedback import Memory

__version__ = "0.3.5-sim"


def hip_reference(block, position, speed):
    """Intersect two torque intervals at the measured joint. Keep the PD gains."""
    age = 0.002 + 0.004
    q, v, ff, kp, kd, cap = block.T
    usable = cap * DT / (DT + age)
    travel = (kp * (DT + age) + kd) * speed
    center = position - (ff + kd * v) / kp
    lower = center + (-usable + np.maximum(travel, 0.0)) / kp
    upper = center + (usable + np.minimum(travel, 0.0)) / kp
    if np.any(lower > upper):
        raise ValueError("no feasible hip position during settling")
    return np.clip(q, lower, upper)


class Controller(Braking):
    def reset(self):
        super().reset()
        self.armed = False
        self.filtered = 0
        self.hip_touched = np.zeros(4, dtype=int)
        self.max_adjustment = 0.0

    def _clock_reset(self):
        super()._clock_reset()
        self.buffer = Memory()

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)
        if (
            legs
            and self.slow_mix
            and self.spin_mix == 1.0
            and not vx
            and wz == request
            and abs(request) <= LOW
        ):
            # Record from the first constant-speed slow contribution, but do
            # not change any reference during the two-clock handover.
            smooth = self.buffer.value(
                err, f * math.sqrt(abs(wz) / YAW_CAP), self.origin
            )
            if self.slow_mix == 1.0:
                self.filtered += int(self.buffer.mix > 0.0)
                u[:4, 0] += 0.205 * FORE * (err - smooth)
                self.armed = True
        else:
            self.buffer = Memory()

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if any(command[:2]) or abs(command[2]) > LOW or self.fold:
            self.armed = False
        elif self.armed and not self.blend and not any(command):
            goal = hip_reference(u[:4], np.asarray(q)[:4], np.asarray(dq)[:4])
            delta = goal - u[:4, 0]
            changed = delta != 0.0
            self.armed = bool(changed.any())
            self.hip_touched += changed
            self.shaped_positions[:4] += changed
            self.max_adjustment = max(self.max_adjustment, float(max(abs(delta))))
            u[:4, 0] = goal
        return u
