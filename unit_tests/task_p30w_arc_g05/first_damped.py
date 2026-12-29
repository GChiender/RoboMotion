"""Pure rotation governor. Simulation only, no plant access."""

import numpy as np
from joined import Joined
from brake_contact import BrakeContact
from core_v03.controller import DT, YAW_CAP, LOW, SIDE, ROLL, TRACK, Q_STAND, _smooth
from reverse import SLEW, DELAY, yaw_rate, brake_arc


class Limited(Joined):
    ceiling = YAW_CAP - 5 * DT * SLEW

    def reset(self):
        super().reset()
        self.braking = False
        self.weight = 0.0

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if command[2]:
            self.braking = abs(command[2]) < self.ceiling and (
                self.braking or abs(command[2]) < abs(self.velocity[2])
            )
        if mode == "stand" and self.turn_tail:
            self.braking = True
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        self.weight = (
            _smooth(1 - abs(self.velocity[2]) / self.ceiling) if self.braking else 0.0
        )
        u[:12, 0] += self.weight * (Q_STAND[:12] - u[:12, 0])
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if (
            np.shape(command) != (3,)
            or any(command[:2])
            or mode not in ("stand", "walk")
        ):
            raise ValueError("pure spin or stand only")
        z = command[2]
        if not np.isfinite(z) or abs(z) > YAW_CAP:
            raise ValueError("invalid mode or request")
        z = np.clip(z, -self.ceiling, self.ceiling)
        # Keep Joined stance and guards, omit Reverse's unbudgeted boost.
        u = BrakeContact.step(self, omega, gravity, q, dq, (0.0, 0.0, z), mode)
        # Same yaw damping gain as the base yaw servo. No angle debt on release.
        velocity = u[12:, 1]
        brake = SIDE * TRACK * ROLL * 3.0 * self.weight * omega[2]
        room = np.min(15.0 - TRACK * ROLL * DT * SLEW - np.sign(brake) * velocity)
        velocity += np.sign(brake) * np.minimum(abs(brake), max(0.0, room))
        return u


class AimPlan:
    """Explicit angle request, separate from a timed pulse. One shot."""

    ceiling = Limited.ceiling
    horizon = ceiling / SLEW
    terminal = LOW
    residual = brake_arc(LOW)

    def __init__(self, target):
        if not np.isfinite(target) or target == 0:
            raise ValueError("require finite nonzero angle")
        self.target = float(target)
        self.sign = np.sign(target)
        self.angle = 0.0
        self.last = None
        self.ticks = 0
        self.status = "running"
        self.timeout = int(np.ceil((abs(target) / self.ceiling * 2 + 2) / DT))

    def next(self, omega, gravity, *, cancel=False):
        if self.status != "running":
            return 0.0
        if cancel or self.ticks >= self.timeout:
            self.status = "cancelled" if cancel else "timeout"
            return 0.0
        if not np.isfinite([omega, gravity]).all() or gravity[2] > -0.65:
            self.status = "invalid"
            return 0.0
        rate = yaw_rate(omega, gravity)
        if self.last is not None:
            self.angle += DT * (rate + self.last) / 2 + DELAY * (rate - self.last)
        self.last = rate
        rem = self.sign * (self.target - self.angle)
        if rem <= self.residual:
            self.status = "released"
            return 0.0
        self.ticks += 1
        return self.sign * np.clip(rem / self.horizon, self.terminal, self.ceiling)
