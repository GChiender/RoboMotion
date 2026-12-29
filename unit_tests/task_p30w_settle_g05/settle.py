"""Offline simulation only. No policy, no plant reads and no transport."""

import numpy as np
from arc import Limited, AimPlan
from arc_contact import Contact
from joined import Joined
from core_v03.settling import hip_reference
from core_v01.controller import REF
from core_v03.controller import (
    DT,
    MID,
    LOW,
    YAW_CAP,
    BOTH,
    SIDE,
    FORE,
    TRACK,
    ROLL,
    Q_STAND,
    split,
    harmonics,
    _smooth,
)
from reverse import SLEW, WHEEL_LIMIT, brake_arc

RESERVE = DT * SLEW * TRACK * ROLL
ROOM = WHEEL_LIMIT - RESERVE


def allocate(x):
    """Keep common speed, contract all differential requests with one factor."""
    if np.max(np.abs(x)) <= ROOM:
        return x
    base = np.clip(x.mean(), -ROOM, ROOM)
    delta = x - base
    ratios = np.divide(
        ROOM - np.sign(delta) * base,
        abs(delta),
        out=np.ones_like(delta),
        where=delta != 0,
    )
    return base + delta * ratios.min()


class Budget:
    def reset(self):
        super().reset()
        self.projections = 0
        self.demand_peak = self.allocated_peak = 0.0

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        if not wheels or vx or self.spin_mix != 1.0 or self.combined:
            return super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)
        theta = self.slow_angle
        super()._slow(u, wz, vx, request, f, err, handover, legs, False)
        # Exactly the v0.3 mixing equations until its per-drive hard clip.
        r = abs(wz) / YAW_CAP
        w = BOTH[self.origin]
        share = split(w)
        fb = 3 * err + (1.8 + 3 * _smooth(1 - r)) * self.integral
        target = (
            r * (w[0, 12:] + harmonics(w, theta)[12:])
            + (vx - SIDE * TRACK * share * fb) * ROLL
        )
        band = (
            (1 - _smooth((self.fast - MID) / MID)) * self.turn_share * _smooth(self.age)
        )
        x = u[12:, 1] + band * (share - 1) * (-SIDE * TRACK) * ROLL * (wz + fb)
        req = x + self.slow_mix * (target - x)
        new = allocate(req)
        self.demand_peak = max(self.demand_peak, abs(req).max())
        self.allocated_peak = max(self.allocated_peak, abs(new).max())
        self.projections += int(req is not new)
        u[12:, 1] = new


class Profile(Budget, Limited):
    """Keep the original stepping reference until the last nonzero input."""

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if not command[2]:
            return super()._analytic(omega, gravity, q, dq, command, mode)
        self.braking = abs(command[2]) < self.ceiling and (
            self.braking or abs(command[2]) < abs(self.velocity[2])
        )
        u = Joined._analytic(self, omega, gravity, q, dq, command, mode)
        self.weight = (
            _smooth(1 - abs(self.velocity[2]) / self.ceiling) if self.braking else 0.0
        )
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if command[2] and self.braking:
            # Both the delayed hip sample and the held command have to fit.
            # Project position only. Torque monitoring stays in the plant.
            u[:4, 0] = hip_reference(u[:4], q[:4], dq[:4])
        if mode == "stand" and not command[2] and self.weight:
            x = u[12:, 1]
            # Same static brake as Limited, in parallel. No reference angle.
            d = SIDE * TRACK * ROLL * omega[2] * 6.0 * self.weight
            x += np.sign(d) * np.minimum(
                abs(d), max(0.0, np.min(ROOM - np.sign(d) * x))
            )
        return u


class Transfer(Budget, Contact):
    """Continuous high speed pitch handover on a settled right return."""

    def reset(self):
        super().reset()
        self.entry_share = 0.0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if self.gap:
            self.entry_share = _smooth((self.prior_peak - MID) / (YAW_CAP - MID))
        return super().step(omega, gravity, q, dq, command, mode)

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if self.active and self.ramped and self.rested and self.entry_share < 1.0:
            # previous_pitch is the unfiltered candidate saved by Transition on THIS tick.
            u[4:12, 0] += (1 - self.entry_share) * (self.previous_pitch - u[4:12, 0])
        return u


def vertical_rate(q, dq, gyro, i):
    s = np.s_[i : i + 9 : 4]
    a, t, k = q[s]
    a -= REF[i]
    ca, sa = np.cos(a), np.sin(a)
    h = 0.32 * (np.cos(t) + np.cos(t + k))
    x = 0.3015 * FORE[i] - 0.32 * (np.sin(t) + np.sin(t + k))
    y = SIDE[i] * 0.21279 * ca + h * sa
    J = np.array(
        [y, 0.32 * (np.sin(t) + np.sin(t + k)) * ca, 0.32 * np.sin(t + k) * ca]
    )
    vz = J @ dq[s] + gyro[0] * (y + 0.067 * SIDE[i]) - gyro[1] * x
    return J, vz


class Direct(Transfer):
    """Same-direction high-speed stress test. No yaw-rate governor."""

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if self.active and not self.rested and not self.ramped and self.age > 1:
            # Complement the old swing support as a short gap tends to zero.
            taper = 1 - _smooth((self.brake_deficit - LOW) / (MID - LOW))
            t = self.phase
            speed = _smooth((abs(self.velocity[2]) - MID) / (YAW_CAP - MID))
            gate = (
                speed
                * taper
                * _smooth((t - 0.5) / 0.225)
                * (1 - _smooth((t - 0.725) / 0.225))
            )
            if gate:
                for i in (2, 1):
                    J, v = vertical_rate(q, dq, omega, i)
                    idx = np.s_[i : i + 9 : 4]
                    k, d = u[idx, 3:5].T
                    a = J / k
                    tau = d / k
                    dt = tau * (-np.expm1(-2 * DT / tau))
                    u[idx, 0] -= gate * dt * v * a / max(1e-8, J @ a)
        return u


class Plan(AimPlan):
    """Use the measured heading rate for preview, stopping only at the explicit endpoint."""

    def next(self, omega, gravity, *, cancel=False):
        command = super().next(omega, gravity, cancel=cancel)
        if not command:
            return 0.0
        left = self.sign * (self.target - self.angle)
        # Never pay for movement in the preceding direction. The discrete ramp
        # is a reference preview only, not a claim of measured body deceleration.
        rate = max(0.0, self.sign * self.last)
        # One held command plus the midpoint of the following interval.
        # Terminal rule is latched. Angular feedback never restarts it.
        if left <= rate * 1.5 * DT:
            self.ticks -= 1
            self.status = "released"
            return 0.0
        desired = np.clip(
            (left - brake_arc(rate)) / self.horizon, self.terminal, self.ceiling
        )
        self.previous = min(
            desired, getattr(self, "previous", self.ceiling) + SLEW * DT
        )
        return self.sign * self.previous
