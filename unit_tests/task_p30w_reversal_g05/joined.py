"""Simulation-only support transfer through the old sign and the new stance."""

from integrated import Integrated
from core_v03.controller import SIDE, TRACK, ROLL, Q_STAND, MID, YAW_CAP, _smooth
import numpy as np


class Joined(Integrated):
    def reset(self):
        super().reset()
        self.reversing = 0
        self.pitch_bounds = 0

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        z = command[2]
        if (
            self.edge
            and z * self.previous_request < 0
            and min(abs(z), abs(self.previous_request)) > MID
            and z * self.velocity[2] < -1e-8
        ):
            self.reversing = np.sign(z)
        if z * self.reversing <= 0 or mode != "walk" or any(command[:2]):
            self.reversing = 0
        # Left and right use different original templates. Clear only reference
        # memory for entry to left. Never reset plant, slew, sensors or drive.
        if self.reversing > 0 and abs(self.velocity[2]) <= 1e-8:
            self.blend = 0.0
            self._forget()
            self._clock_reset()
            self.integral = 0.0
            self.ripple.fill(0.0)
        previous = self.previous_pitch.copy()
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if self.reversing:
            v = self.velocity[2] * self.reversing
            if v < 1e-8:
                weight = min(abs(v) / YAW_CAP, 1.0)
                if self.reversing > 0:
                    weight = _smooth(weight)
                u[:12, 0] = Q_STAND[:12] + weight * (u[:12, 0] - Q_STAND[:12])
            elif self.reversing < 0:
                u[4:12, 0] += 0.5 * (previous - u[4:12, 0])
                if self.age <= 1:
                    # First stance: zero-delay thigh drives, delayed encoders.
                    # Project only out-of-range targets, then run inherited guards.
                    block = u[4:8]
                    target, vel, ff, kp, kd, cap = block.T
                    speed = np.asarray(dq)[4:8]
                    pos = np.asarray(q)[4:8] + 0.002 * speed
                    center = pos - (ff + kd * (vel - speed)) / kp
                    bounded = np.clip(target, center - cap / kp, center + cap / kp)
                    self.pitch_bounds += int(np.count_nonzero(target != bounded))
                    block[:, 0] = bounded
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if self.flip < 0 and self.boost:
            # Give the diagonal a second stance before full differential feedback.
            factor = 1 - 0.5 * (1 - _smooth(self.age - 2))
            u[12:, 1] += SIDE * (TRACK * ROLL) * self.boost * (1 - factor)
            self.boost *= factor
        return u
