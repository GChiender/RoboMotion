"""Offline simulation of bounded differential wheel feedback during a reversal."""

import numpy as np
from brake_contact import BrakeContact
from core_v03.controller import DT, ROLL, SIDE, TRACK, MID, YAW_CAP, _smooth, TURNS

SLEW = 5.0
DELAY = 0.005
WHEEL_LIMIT = 15.0


def brake_arc(v):
    """Signed area after accepting zero starting on the following tick."""
    n = int(abs(v) / (SLEW * DT))
    return np.sign(v) * DT * n * (abs(v) - SLEW * DT * (n + 1) / 2)


def yaw_rate(omega, down):
    """Body gyro projected to the Euler heading rate after the tilt guard."""
    return -(omega[1] * down[1] + omega[2] * down[2]) / (down[1] ** 2 + down[2] ** 2)


class Reverse(BrakeContact):
    def reset(self):
        super().reset()
        self._cancel_correction()

    def _cancel_correction(self):
        self.flip = 0
        self.prior_rate = self.incoming = self.yawcmd = self.boost = self.debt = 0.0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        prev, gap, v0 = self.previous_request, self.gap, self.velocity[2]
        u = super().step(omega, gravity, q, dq, command, mode)
        yaw = command[2]
        pure = mode == "walk" and not any(command[:2]) and not any(self.velocity[:2])
        self.boost = 0.0
        if not pure or abs(yaw) <= MID or yaw * self.flip <= 0:
            self._cancel_correction()
        if (
            pure
            and gap
            and prev * yaw < 0
            and min(abs(prev), abs(yaw)) > MID
            and v0 * yaw < -1e-8
        ):
            self.flip = np.sign(yaw)
            self.incoming = abs(v0) / YAW_CAP
            self.prior_rate = yaw_rate(omega, gravity)
        if not self.flip:
            return u

        # Integrate only the elapsed interval. Undo the nominal gyro sample age
        # using its two available rates. No future yaw command or pose access.
        rot = yaw_rate(omega, gravity)
        self.debt += DT * (self.yawcmd - (self.prior_rate + rot) / 2) - DELAY * (
            rot - self.prior_rate
        )
        self.yawcmd = yaw
        self.prior_rate = rot
        v = self.velocity[2]
        if self.flip * v <= MID or self.origin != self.flip:
            return u

        # The extra coasting allowance is empirical and direction dependent.
        # It is applied to heading feedback only, never to the received request.
        reserve = 2 + 3 * (1 - self.incoming) * int(v > 0)
        error = self.debt - brake_arc(v) - yaw * DT * reserve
        gain = 4 * TURNS[self.flip][0] / 0.55
        if v > 0:
            gain *= _smooth(self.incoming)
        blend = _smooth(self.age - 1) * _smooth((abs(v) - MID) / (YAW_CAP - MID))
        demand = blend * gain * error
        signed = -SIDE * np.sign(demand)
        room = np.min(WHEEL_LIMIT - signed * u[12:, 1])
        # Reserve one reference slew increment on every wheel. This is a
        # feedback term in wheel coordinates, not a new accepted yaw rate.
        budget = min(2 * YAW_CAP, max(0, room / (TRACK * ROLL) - DT * SLEW))
        self.boost = np.sign(demand) * min(abs(demand), budget)
        u[12:, 1] -= SIDE * (TRACK * ROLL) * self.boost
        return u
