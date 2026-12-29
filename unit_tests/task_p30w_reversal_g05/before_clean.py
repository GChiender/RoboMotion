"""Causal, simulation-only yaw error feedback while commanded to reverse."""

import numpy as np
from brake_contact import BrakeContact
from core_v03.controller import DT, ROLL, SIDE, TRACK, MID, YAW_CAP, _smooth, TURNS


def brake_arc(v):
    """Signed area of future accepted velocities if released next tick."""
    n = int(abs(v) / (5 * DT))
    return np.sign(v) * DT * n * (abs(v) - 5 * DT * (n + 1) / 2)


def yaw_rate(omega, down):
    return -(omega[1] * down[1] + omega[2] * down[2]) / (down[1] ** 2 + down[2] ** 2)


class Reverse(BrakeContact):
    strategy = "phase_band_guard"

    def reset(self):
        super().reset()
        self.flip = 0
        self.debt = self.prior_rate = self.boost = 0.0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        prev = self.previous_request
        gap = self.gap
        v0 = self.velocity[2]
        u = super().step(omega, gravity, q, dq, command, mode)
        yaw = command[2]
        pure = mode == "walk" and not any(command[:2]) and not any(self.velocity[:2])
        self.boost = 0.0
        if not pure or abs(yaw) <= MID or yaw * self.flip <= 0:
            self.flip = 0
            self.debt = 0.0
        if (
            pure
            and gap
            and prev * yaw < 0
            and min(abs(prev), abs(yaw)) > MID
            and v0 * yaw < -1e-8
        ):
            self.flip = np.sign(yaw)
            self.prior_rate = yaw_rate(omega, gravity)
        if not self.flip:
            return u
        rot = yaw_rate(omega, gravity)
        onset, mode_gain, squash = self.strategy.split("_")
        self.debt += DT * (yaw - (self.prior_rate + rot) / 2) - 0.005 * (
            rot - self.prior_rate
        )
        self.prior_rate = rot
        v = self.velocity[2]
        if self.flip * v <= MID or self.origin != self.flip:
            return u
        err = self.debt - brake_arc(v)
        f = TURNS[self.flip][0]
        gain = {"old": 0, "loop": 4 * 1.8, "band": 4 * f, "stance": 4 * f / 0.55}[
            mode_gain
        ]
        blend = {
            "phase": _smooth(self.age - 1),
            "first": _smooth(self.age),
            "half": _smooth(2 * self.age - 1),
        }[onset] * _smooth((abs(v) - MID) / (YAW_CAP - MID))
        demand = blend * gain * err
        signed = -SIDE * np.sign(demand)
        room = np.min(15.0 - signed * u[12:, 1])
        budget = max(0, room / (TRACK * ROLL) - DT * 5)
        self.boost = np.sign(demand) * min(abs(demand), budget)
        if squash == "soft":
            self.boost = budget * np.tanh(demand / max(budget, 1e-8))
        if squash == "limit":
            self.boost = np.clip(self.boost, -YAW_CAP, YAW_CAP)
        if squash == "loop":
            self.boost = np.clip(self.boost, -2 * YAW_CAP, 2 * YAW_CAP)
        u[12:, 1] -= SIDE * (TRACK * ROLL) * self.boost
        return u
