"""Pressure-only, constant-rate stress comparison. Not a rate-limited interface."""

from core_v01.controller import WHEEL_RADIUS, REF
from core_v03.controller import DT, LOW, TRACK, TURNS, _smooth
from load_return import Landed, reliability
from pressure import LIVE, RawTurn
import numpy as np

# Fixed approximation from the frozen plant. This is a set-point scale,
# not a hard load limit, pressure reading or estimate of the real payload.
STATIC_SHARE = 57.2697625 * 9.81 / 4


def wheel_check(omega, gravity, q, dq):
    speed = WHEEL_RADIUS * max(abs(dq[12:]))
    moving = (speed - 0.03) / (LOW * TRACK - 0.03)
    return min(reliability(omega, gravity, q, dq), 1.0 - _smooth(moving))


def jacobian(q, g):
    """Downward wheel reach derivative along [d_thigh,d_calf]=[-1/2,1]."""
    a = q[2] - REF[2]
    t, k = q[6], q[10]
    gz = np.cos(a) * g[2] - np.sin(a) * g[1]
    return 0.16 * (
        (np.cos(t) - np.cos(t + k)) * g[0] + gz * (np.sin(t + k) - np.sin(t))
    )


def reduce_extension(u, q, dq, g, weight):
    if weight <= 0:
        return
    ix = [6, 10]
    goal, vel, ff, p, d, _ = u[ix].T
    effort = ff + p * (goal - q[ix] - 0.002 * dq[ix]) + d * (vel - dq[ix])
    extra = effort[1] - 0.5 * effort[0] - STATIC_SHARE * max(jacobian(q, g), 0.1)
    if extra > 0:
        u[10, 0] -= weight * extra / p[1]


class Firm(Landed):
    entry_check = staticmethod(wheel_check)

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        # The overlap decision uses a lower-speed template. Do not force its
        # touchdown to match a fully running oscillator.
        if not self.motion_ticks or command[2] >= 0 or self.entry_rate < LIVE - 1.0e-8:
            return RawTurn._analytic(self, omega, gravity, q, dq, command, mode)
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        t = self.phase
        gate = _smooth((t - 0.05) / 0.225) * (1.0 - _smooth((t - 0.5) / 0.45))
        gate *= 1.0 - _smooth(DT * self.motion_ticks * TURNS[-1][0] - 1.0)
        reduce_extension(u, q, dq, gravity, gate)
        return u
