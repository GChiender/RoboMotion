"""Offline body-axis memory washout for a ramped, still-moving right restart."""

import numpy as np
from brake_contact import BrakeContact
from core_v03.controller import DT, _smooth


class Drift(BrakeContact):
    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        # Keep the inherited controller through the first gait cycle.
        # In a turning frame, old longitudinal error loses alignment with the
        # current rolling direction. Leak that component by accumulated accepted
        # angle, retaining lateral support and yaw PI unchanged. Avoid fading
        # the wheel correction during active spin-down.
        if (
            self.active
            and self.ramped
            and not self.rested
            and (not self.anchor or abs(wz) == self.anchor)
        ):
            arc = abs(wz) * DT * _smooth(self.age - 1.0)
            self.drift[0] *= np.exp(-arc)
        return super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)
