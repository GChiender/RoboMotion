"""Pure-spin simulation candidate. No transport, optimizer or simulator state."""

import numpy as np
from core_v03.controller import (
    DT,
    LOW,
    MID,
    YAW_CAP,
    FORE,
    SIDE,
    TRACK,
    ROLL,
    TURNS,
    Q_STAND,
    _smooth,
    harmonics,
    split,
)
from core_v03.settling import hip_reference
from settle import Profile, Plan, allocate, ROOM


class Fused:
    def reset(self):
        super().reset()
        self.fast_projections = 0
        self.fast_demand = 0.0
        self.fast_prediction = 0.0

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        gain = min(
            _smooth((abs(wz) - MID) / (YAW_CAP - MID)) * self.turn_share, handover
        )
        super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)
        if not gain or not wheels or vx or self.spin_mix != 1.0 or self.combined:
            return
        w = TURNS[self.origin][1]
        theta = (self.angle - DT * f) % 1.0
        pi = self.integral * np.exp(
            -DT * self.decay[self.origin] * gain * self.spin_mix
        )
        target = (
            w[0, 12:]
            + harmonics(w, theta)[12:]
            - split(w) * SIDE * TRACK * (3 * err + 1.8 * pi) * ROLL
        )
        before = u[12:, 1]
        estimate = before + gain * (target - before)
        self.fast_demand = max(self.fast_demand, abs(estimate).max())
        if max(abs(estimate)) > ROOM:
            fused = allocate(estimate)
            if gain >= 1.0:
                raise ValueError("no wheel margin")
            prior = (fused - gain * target) / (1.0 - gain)
            if np.max(abs(prior)) > ROOM + 1.0e-10:
                raise ValueError("wheel allocation infeasible")
            before[:] = prior
            self.fast_projections += 1
        self.fast_prediction = max(
            self.fast_prediction, max(abs(before + gain * (target - before)))
        )

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        if self.spin_mix == 1.0 and not self.combined:
            assert np.max(abs(u[12:, 1])) <= ROOM + 1.0e-9
        super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)


class Spin(Fused, Profile):
    """Use only the delayed input sensors and the stored gait references."""

    def reset(self):
        super().reset()
        self.hip_forecast = None

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if self.braking and command[2]:
            share = 1.0 - _smooth((abs(self.velocity[2]) - MID) / (self.ceiling - MID))
            hips = u[:4, 0]
            skew = FORE @ (hips - Q_STAND[:4]) / 4
            pos = FORE @ (q[:4] - Q_STAND[:4]) / 4
            servo = np.mean(u[:4, 4] / u[:4, 3])
            # Backward Euler for a first order impedance, projected on [1,1,-1,-1].
            # Common heave, roll and diagonal modes keep their previous reference.
            hips -= share * FORE * (skew + (DT / (servo + DT)) * pos)
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        # A short return to the ceiling must not disable the guard.
        u[:4, 0] = hip_reference(u[:4], q[:4], dq[:4])
        displacement = (FORE @ (q[:4] - Q_STAND[:4])) * 0.447 / (4 * 0.3015)
        speed = (FORE @ dq[:4]) * 0.447 / (4 * 0.3015)
        self.hip_forecast = float(displacement + DT * speed)
        return u


class Approach(Plan):
    """A relative target at restart. Cancel, timeout and release all latch zero."""

    def __init__(self, target, controller):
        super().__init__(target)
        self.controller = controller

    def next(self, omega, gravity, *, cancel=False):
        original = self.target
        if self.status == "running" and self.last is not None and not cancel:
            preview = self.controller.hip_forecast
            if preview is None or not np.isfinite(preview):
                self.status = "invalid"
                return 0.0
            left = self.sign * (original - self.angle)
            band = self.horizon * MID
            share = 1.0 - _smooth((left - band) / band)
            # Preview has a hard bound of one low-rate horizon. The target
            # itself, the integrated gyro angle and the scoring origin are fixed.
            self.target -= share * np.clip(
                preview, -LOW * self.horizon, LOW * self.horizon
            )
        try:
            return super().next(omega, gravity, cancel=cancel)
        finally:
            self.target = original


def fresh():
    """Bind one simulated controller and one angle plan, with no process-wide state."""
    ctrl = Spin()
    return (lambda: ctrl), (lambda target: Approach(target, ctrl))
