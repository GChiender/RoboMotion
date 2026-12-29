from first_impl import Limited, AimPlan
from core_v03.controller import SIDE, ROLL, TRACK, Q_STAND, _smooth
import numpy as np


class Damp(Limited):
    k = 3.0
    soften = True

    def reset(self):
        super().reset()
        self.off = False
        self.weight = 0.0

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if command[2]:
            self.off = abs(command[2]) < self.ceiling and (
                self.off or abs(command[2]) < abs(self.velocity[2])
            )
        if mode == "stand" and self.turn_tail:
            self.off = True
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        self.weight = (
            _smooth(1 - abs(self.velocity[2]) / self.ceiling) if self.off else 0.0
        )
        if self.soften:
            u[:12, 0] += self.weight * (Q_STAND[:12] - u[:12, 0])
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        u[12:, 1] += np.clip(
            SIDE * TRACK * ROLL * self.k * self.weight * omega[2],
            -14.99 - u[12:, 1],
            14.99 - u[12:, 1],
        )
        return u
