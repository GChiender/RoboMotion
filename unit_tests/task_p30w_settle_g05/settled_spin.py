"""Relative-angle pure-spin candidate, limited in simulation only. No transport."""

import numpy as np
from core_v03.controller import DT, FORE, Q_STAND
from core_v03.settling import hip_reference
from angle_control import Spin, Approach


class Settled(Spin):
    """Unload the fore/aft hip deflection across the last command and the stand."""

    def reset(self):
        super().reset()
        self.previous_skew = 0.0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        x = self.hip_forecast
        # Equal weight on gyro-only stopping and a geometric forecast.
        # Only the deflection supported in both of the last two ticks counts.
        self.hip_forecast = (
            0.5 * np.sign(x) * max(0.0, min(abs(x), np.sign(x) * self.previous_skew))
        )
        self.previous_skew = x
        if mode == "stand" and not any(command) and self.weight:
            # Match the terminal modal stiffness using the current MIT gains.
            # No azimuth target, simulator signal or post-release turn command.
            pos = FORE @ (q[:4] - Q_STAND[:4]) / 4
            ref = FORE @ (u[:4, 0] - Q_STAND[:4]) / 4
            tau = np.mean(u[:4, 4] / u[:4, 3])
            u[:4, 0] -= FORE * self.weight * (ref + pos * DT / (DT + tau))
            u[:4, 0] = hip_reference(u[:4], q[:4], dq[:4])
        return u


def paired():
    device = Settled()
    return (lambda: device), (lambda target: Approach(target, device))
