"""Body motion during a fast same-sign return. Keep wheel and leg gains."""

import sys
from itertools import product
import numpy as np
from carry import (
    Live,
    study,
    straight,
    ROOT,
    Transfer,
    DT,
    MID,
    LOW,
    YAW_CAP,
    TURNS,
    _smooth,
    SIDE,
)
from core_v01.controller import FORE, REF
from settle import vertical_rate


def balance(u, omega, gravity, q, dq, style, share):
    # Linearized central stance. Positive body roll raises left corners in world.
    # Contract that side and extend the other side to oppose the body motion.
    length = -0.32 * (np.sin(q[4:8]) + np.sin(q[4:8] + q[8:12])) + FORE * 0.3015
    height = 0.32 * (np.cos(q[4:8]) + np.cos(q[4:8] + q[8:12]))
    a = q[:4] - REF
    width = SIDE * (0.067 + 0.21279 * np.cos(a)) + height * np.sin(a)
    rate = omega[0] * width - omega[1] * length
    tilt = -gravity[1] * width - gravity[0] * length
    tau = u[8:12, 4] / u[8:12, 3]
    dt = DT * tau / (DT + tau)
    if style == "roll":
        delta = dt * omega[0] * width
    if style == "pitch":
        delta = -dt * omega[1] * length
    if style == "damper":
        delta = dt * rate
    if style == "tick":
        delta = DT * rate
    if style == "imp":
        delta = tau * rate
    if style == "level":
        delta = tilt / 2
    if style == "lead":
        delta = tilt / 2 + dt * rate
    if style == "pd":
        delta = tilt + tau * rate
    if style == "half":
        delta = dt * (tilt / tau + rate)
    if style == "full":
        delta = tilt
    if style == "base":
        return
    j = 0.16 * np.cos(a) * (np.sin(q[4:8] + q[8:12]) - np.sin(q[4:8]))
    dk = share * np.clip(delta / np.minimum(-0.10, j), -0.16, 0.16)
    u[8:12, 0] += dk
    u[4:8, 0] -= 0.5 * dk


class Suspension(Live):
    variant = "live-damper"

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        via, style = self.variant.split("-")
        if self.carried and via != "cold" or self.active and via == "cold":
            progress = (
                (self.carried - 1) * DT * TURNS[-1][0] if via != "cold" else self.age
            )
            gate = 1.0 - _smooth(progress - 1.0)
            if via == "all":
                gate = 1.0
            if via == "warm":
                gate *= 1.0 - self.scale
            if gate:
                balance(u, omega, gravity, q, dq, style, gate)
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if self.variant.startswith("cold-"):
            return Transfer.step(self, omega, gravity, q, dq, command, mode)
        return super().step(omega, gravity, q, dq, command, mode)


def run(args):
    label, k = args
    Suspension.variant = label
    try:
        return dict(name=label, status="ok", **straight(k, Suspension))
    except (ValueError, AssertionError, KeyError) as e:
        sh, mu, r, n, g, s, m = k
        return dict(name=label, status=repr(e), shape=sh, mu=mu, r=r, n=n, pause=g, m=m)


if __name__ == "__main__":
    names = [
        f"{x}-{s}"
        for x in ("live", "cold")
        for s in (
            "base",
            "damper",
            "roll",
            "pitch",
            "tick",
            "imp",
            "level",
            "lead",
            "pd",
            "half",
            "full",
        )
    ]
    keys = [
        ("step", 0.9, -1.3, n, g, 1, 150)
        for g in (2, 3, 4)
        for n in (150, 155, 162, 168, 170, 171, 172)
    ]
    study(ROOT / sys.argv[1], names, keys, run)
