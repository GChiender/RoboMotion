"""Model-based horizontal drift memory attenuation ablations."""

from brake_contact import BrakeContact
from core_v03.controller import DT, _smooth
import numpy as np
from probe import main
import sys


class Washout(BrakeContact):
    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        if self.active and self.ramped and not self.rested:
            term, kind = self.tag.split("_")
            e = _smooth(self.age - 1)
            if term == "quarter":
                ang = abs(wz) / (np.pi / 2)
            if term == "gyro":
                ang = abs(omega[2])
            if term == "turn":
                ang = abs(wz) / (2 * np.pi)
            if term == "half":
                ang = abs(wz) / np.pi
            if term == "yaw":
                ang = abs(wz)
            if term == "wave":
                ang = f
            if kind == "early":
                e *= 1.0 - _smooth(self.age - 2)
            if kind == "high":
                e *= blend
            if kind == "nominal":
                e *= abs(wz) == self.anchor or not self.anchor
            if kind == "handoff":
                e *= 1.0 - _smooth(self.age - 3)
            self.drift[0] *= np.exp(-DT * e * ang)
        super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:], Washout)
