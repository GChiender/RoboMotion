"""Causal turn restart for the offline P30W model. No transport."""

import numpy as np
from core_v03.controller import (
    MID,
    YAW_CAP,
    SIDE,
    ROLL,
    TRACK,
    TURNS,
    DT,
    Q_STAND,
    _smooth,
)
from restart_join import Join
from impact.lift import correct_lift


class Transition(Join):
    """Preserve forecast for first commands, mixed motion and slow runs."""

    options = ("tau",)

    def __init__(self):
        super().__init__("forecast")

    def reset(self):
        super().reset()
        self.profile = "paced"
        self.active = False
        self.edge = False
        self.left_hold = False
        self.rested = False
        self.ramped = False
        self.prior_peak = 0.0
        self.heading_error = 0.0
        self.previous_pitch = Q_STAND[4:12].copy()

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        cmd = np.asarray(command, dtype=float)
        if (
            cmd.shape != (3,)
            or not np.isfinite(cmd).all()
            or abs(cmd[2]) > YAW_CAP + 1e-7
        ):
            raise ValueError("invalid mode or request")
        pure = mode == "walk" and not any(cmd[:2]) and not any(self.velocity[:2])
        z = cmd[2] if pure else 0.0
        self.edge = bool(z and self.gap and self.previous_request)
        if not z or z > 0:
            self.active = False
            self.profile = "paced"
        if not z or z > 0:
            self.left_hold = False
        if self.edge:
            # The left template has a different release transient. Preserve
            # its PI and brake amplitude on a low-speed return to left yaw.
            if self.previous_request > MID and abs(z) > MID and not self.quiet_frames:
                if z > 0 and self.origin and abs(self.velocity[2]) <= MID:
                    self._clock_reset()
                elif z < 0 and not self.blend:
                    self.anchor, self.scale = abs(z), 0.0
                    self.left_hold = True
            # If one regular recovery increment already undoes the brake,
            # keep stepping. Use the same numerical zero as the gait clock.
            self.active = bool(
                z < 0
                and self.previous_request < 0
                and self.prior_peak > MID
                and self.velocity[2] <= 1e-8
                and not (self.anchor and self.scale + 0.08 >= 1.0)
            )
            self.prior_peak = 0.0
            if self.active:
                self.rested = bool(self.quiet_frames)
                self.ramped = abs(z) <= 5 * DT
                self.profile = "split" if self.rested and not self.ramped else "paced"
                # Restart only reference generation. Preserve accepted velocity,
                # pitch guard, sensor histories, plant and queued commands.
                self._forget()
                self._clock_reset()
                self.integral = self.heading_error = self.blend = self.anchor = 0.0
                self.scale = 1.0
        if z:
            self.prior_peak = max(self.prior_peak, abs(z))
        elif not pure:
            self.prior_peak = 0.0
        u = super().step(omega, gravity, q, dq, command, mode)
        if self.active and not self.rested:
            rate = self.velocity[2]
            self.heading_error += DT * (rate - omega[2])
            # Inherit 1.8/s from Core's wheel PI. No open-loop extra turn
            # after release. Use the same available differential on both sides.
            gain = _smooth(self.age - 1) * _smooth((-rate - MID) / (YAW_CAP - MID))
            corr = -SIDE * TRACK * ROLL * gain * 1.8 * self.heading_error
            room = np.min(15.0 - np.sign(corr) * u[12:, 1])
            u[12:, 1] += np.sign(corr) * np.minimum(abs(corr), room)
        return u

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if self.active and self.edge:
            self.restarting = True
        saved = self.decay[-1]
        if self.active or self.left_hold:
            self.decay[-1] = 0.0
        try:
            u = super()._analytic(omega, gravity, q, dq, command, mode)
        finally:
            self.decay[-1] = saved
        # All reference shaping precedes the inherited position guards.
        raw = u[4:12, 0].copy()
        if self.active:
            if not self.ramped:
                self._direct_lift(u, omega, q)
            else:
                if not self.rested and self.origin and self.age <= 1.0:
                    attainable = min(YAW_CAP, 5 * DT * self.start_ticks)
                    ratio = min(1.0, abs(self.velocity[2]) / attainable)
                    shift = (1.0 - np.sqrt(ratio)) * DT * TURNS[self.origin][0]
                    self.lag += shift
                    self.angle = (self.angle - shift) % 1.0
                    self.elapsed = self.angle
                u[4:12, 0] += 0.5 * (self.previous_pitch - u[4:12, 0])
        self.previous_pitch = raw
        return u

    def _direct_lift(self, u, omega, q):
        correct_lift(self, u, omega, q, "takeoff" if self.rested else "rate")
