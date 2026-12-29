"""Phase-slewed restart for successive in-place turns in a walk. Simulation only."""

import numpy as np
from ..controller import Controller as Previous, DT, TURNS

__version__ = "0.3.1"


def correction(cycles, hz, offset):
    """Start on the previous support. Limit frequency change to |hz - 1.9|."""
    if not offset or cycles <= 1.0:
        return 0.0
    time = max(1.0 / hz, 1.5 * abs(offset) / (hz - 1.9))
    x = min((cycles - 1.0) / (hz * time), 1.0)
    return offset * x * x * (3.0 - 2.0 * x)


class Controller(Previous):
    """Propagate only the clock, never force or speed, across a zero request."""

    def reset(self):
        super().reset()
        self._forget()
        self.guarding = False
        self.calf_adjustments = np.zeros(4, dtype=int)
        self.max_calf_change = 0.0

    def _forget(self):
        self.direction = 0
        self.elapsed = 0.0
        self.offset = 0.0

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        starting = not self.blend
        previous = self.origin
        mixed = bool(np.any(self.velocity[:2]))
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if (
            mode != "walk"
            or mixed
            or np.any(command[:2])
            or self.stage == "old"
            or (self.blend and self.spin_mix < 1.0)
        ):
            self._forget()
        elif self.origin:
            if starting and self.direction:
                # Swap diagonal pairs when reversing after a completed stop.
                swap = 0.5 if self.origin != self.direction else 0.0
                self.offset = (self.elapsed + swap + 0.5) % 1.0 - 0.5
            elif self.origin != previous:
                self.offset = 0.0
            self.direction = self.origin
            if self.offset:
                self.elapsed = (self.age + self.offset) % 1.0
                # Parent stores the phase of the next decision. Do not perturb
                # the exact initial support or the initial acceleration.
                if self.age > 1.0:
                    self.angle = (
                        self.age
                        + correction(self.age, TURNS[self.direction][0], self.offset)
                    ) % 1.0
            else:
                self.elapsed = self.angle
        elif self.direction:
            self.elapsed = (self.elapsed + DT * TURNS[self.direction][0]) % 1.0
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if not self.blend:
            self.guarding = False
        elif self.offset and self.high_rate and self.age > 1.0:
            self.guarding = True
        if self.guarding:
            # A phased restart may change which calf carries the load through
            # deceleration. Retain the guard until the support transfer ends.
            block = u[8:12]
            goal = project_calf(block, np.asarray(q)[8:12], np.asarray(dq)[8:12])
            delta = goal - block[:, 0]
            self.calf_adjustments += delta != 0
            self.shaped_positions[8:12] += delta != 0
            self.max_calf_change = max(self.max_calf_change, float(max(abs(delta))))
            block[:, 0] = goal
        return u


def project_calf(block, position, speed):
    """Reference bound for zero-delay pitch drives. Not an actuator model."""
    age = 0.002
    q, v, ff, kp, kd, cap = block.T
    usable = cap * DT / (DT + age)
    # Extremes of a constant-speed hold and a virtual stop at the sample.
    travel = (kp * (DT + age) + kd) * speed
    center = position - (ff + kd * v) / kp
    lower = center + (-usable + np.maximum(travel, 0.0)) / kp
    upper = center + (usable + np.minimum(travel, 0.0)) / kp
    if np.any(lower > upper):
        raise ValueError("calf projection infeasible")
    return np.clip(q, lower, upper)
