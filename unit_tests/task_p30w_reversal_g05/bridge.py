"""Reverse-transfer experiments. Fade old leg references before the zero crossing."""

from integrated import Integrated
from core_v03.controller import Q_STAND, YAW_CAP, MID, _smooth
import numpy as np


class Bridge(Integrated):
    variant = "exit"

    def reset(self):
        super().reset()
        self.reversing = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if self.flip < 0 and self.boost:
            from core_v03.controller import SIDE, TRACK, ROLL

            pts = self.variant.split("+")
            ratio = 1.0
            if "post" in pts:
                ratio = _smooth(self.age - 2)
            if "gradual" in pts:
                ratio = _smooth((self.age - 1) / 2)
            if "delayed" in pts:
                ratio = _smooth(self.age - 1.5)
            if "early" in pts and "roll" not in pts:
                ratio = _smooth(self.age - 1)
            if "bound" in pts:
                ratio = 1 - 0.5 * (1 - _smooth(self.age - 2))
            if "angle" in pts:
                ratio = _smooth(1 - abs(gravity[1]) * 0.447 / (0.038))
            if "att" in pts:
                ratio = _smooth(1 - abs(gravity[1]) * 0.447 / (0.038 / 2))
            u[12:, 1] += SIDE * (TRACK * ROLL) * self.boost * (1 - ratio)
            self.boost *= ratio
        return u

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        z = command[2]
        if (
            self.edge
            and z * self.previous_request < 0
            and min(abs(z), abs(self.previous_request)) > MID
            and z * self.velocity[2] < -1e-8
        ):
            self.reversing = np.sign(z)
        if z * self.reversing <= 0 or mode != "walk" or any(command[:2]):
            self.reversing = 0
        pts = self.variant.split("+")
        v0 = self.velocity[2] * self.reversing
        if self.reversing and v0 <= 1e-8 and v0 >= -1e-8:
            if "neutral" in pts:
                self.blend = 0.0
            if "rest" in pts or "reset" in pts:
                self._forget()
                self._clock_reset()
                self.integral = 0.0
                if "rest" in pts:
                    self.ripple.fill(0.0)
            if "damp" in pts:
                self.blend = 0.0
                self.anchor = 0.0
                self.scale = 0.0
        last = self.previous_pitch.copy()
        right = self.reversing < 0 and v0 >= -1e-8
        saved = self.decay[-1]
        if right and "pi" in pts:
            self.decay[-1] = 0.0
        try:
            u = super()._analytic(omega, gravity, q, dq, command, mode)
        finally:
            self.decay[-1] = saved
        if not self.reversing:
            return u
        v = self.velocity[2] * self.reversing
        pts = self.variant.split("+")
        ratio = min(abs(v) / YAW_CAP, 1)
        weight = ratio
        if "hold" in pts:
            # Ease the old support to neutral without swinging the opposite leg.
            if self.edge:
                self.past = u[:12, 0].copy()
            if v < 1e-8:
                u[:12, 0] = self.past
        if "cubic" in pts:
            weight = _smooth(weight)
        if "quad" in pts:
            weight = weight**2
        if "release" in pts:
            weight = _smooth(abs(v) / MID)
        if v < 1e-8 and "enteronly" not in pts:
            u[:12, 0] = Q_STAND[:12] + weight * (u[:12, 0] - Q_STAND[:12])
            if "brake" in pts:
                u[12:, 1] *= _smooth(abs(v) / MID)
            if "wheel" in pts:
                u[12:, 1] *= weight
            if "clear" in pts and abs(v) < 1e-8:
                self.integral = 0
        if v > 1e-8 and self.age <= 1 and "enter" in pts:
            u[:12, 0] = Q_STAND[:12] + weight * (u[:12, 0] - Q_STAND[:12])
        if right and v > 1e-8:
            if "trapezoid" in pts:
                u[4:12, 0] += 0.5 * (last - u[4:12, 0]) * (1 - _smooth(self.age - 1))
            if "pitch" in pts:
                u[4:12, 0] += 0.5 * (last - u[4:12, 0])
            if "direct" in pts:
                from impact.lift import correct_lift

                prior = self.restarting
                self.restarting = True
                correct_lift(self, u, omega, q, "rate")
                self.restarting = prior
            if "slow" in pts and self.age <= 1:
                from core_v03.controller import TURNS, DT

                self.angle = (
                    self.angle - (1 - np.sqrt(ratio)) * DT * TURNS[self.origin][0]
                ) % 1.0
                self.elapsed = self.angle
            if "roll" in pts or "plane" in pts:
                # Linearized plane: y*roll+x*pitch vertical mismatch, map to paired knee/thigh IK.
                from core_v03.controller import SIDE, FORE, TRACK

                residual = SIDE * TRACK * gravity[1]
                if "plane" in pts:
                    residual = residual + 0.3015 * FORE * gravity[0]
                gain = 0.5 if "half" in pts else 1.0
                corr = (gain * residual / (0.64 * np.sin(0.79))) * (
                    1.0 - _smooth(self.age - 1) if "early" in pts else 1.0
                )
                if "flip" in pts:
                    corr = -corr
                u[4:8, 0] -= corr
                u[8:12, 0] += 2 * corr
            if "guard" in pts or "predict" in pts:
                from core_v03.continuous import project_calf

                s = slice(4, 8)
                r, vref, ff, kp, kd, lim = u[s].T
                tau = ff + kp * (r - q[s] - 0.002 * dq[s]) + kd * (vref - dq[s])
                if "guard" in pts or np.any(abs(tau) > lim * 0.02 / 0.022):
                    u[s, 0] = project_calf(u[s], q[s], dq[s])
        return u
