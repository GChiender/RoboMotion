"""Analytic Core 0.2. SI units, delayed proprioception only, offline simulation."""

import numpy as np

from core_v01.controller import (
    Controller as Base,
    FORE,
    SIDE,
    REF,
    TRACK,
    WHEEL_RADIUS,
    Q_STAND,
    targets,
    _smooth,
)

DIAGONAL = np.array([0.0, 0.5, 0.5, 0.0])
HARMONICS = 2 * np.pi * np.arange(1, 4)


class Controller(Base):
    """Reuse the frozen posture, interlocks, velocity ramp and gait clock."""

    def reset(self):
        super().reset()
        self.turn_share = 0.0
        self.ripple = np.zeros(3, dtype=complex)
        self.spin = 0.0
        self.initial_tick = 0

    def _correction(self, error):
        # Project the current angular-rate error onto the first three gait
        # harmonics. Rotate back with phase lead. Never use future IMU frames.
        phase = self.phase * HARMONICS
        self.ripple *= 0.985
        self.ripple += 0.016 * error * np.exp(-1j * phase)
        self.ripple *= 0.09 / np.maximum(0.09, abs(self.ripple))
        return np.real(self.ripple @ np.exp(1j * (phase + 0.6)))

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        was_stepping = self.blend > 0.0
        base = super().step(omega, gravity, q, dq, command, mode)
        # Build impedance over a short lead-in for a non-neutral capture.
        # Scale kd with sqrt(kp) so the nominal damping ratio is retained.
        if self.initial_tick < 5:
            if (
                self.fold
                or np.any(command)
                or mode == "sit"
                or np.array_equal(q[:12], Q_STAND[:12])
            ):
                self.initial_tick = 5
            else:
                fraction = 0.33 + 0.16 * self.initial_tick
                base[:12, 3] *= fraction
                base[:12, 4] *= np.sqrt(fraction)
                self.initial_tick += 1
        if not self.blend:
            self.ripple.fill(0.0)
            self.turn_share = 0.0
            self.spin = 0.0
            return base

        vx, vy, wz = self.velocity
        # Compare yaw-induced lateral velocity at a hip with commanded vy.
        # Keep the selected gait through spin-down. Bound changes on mixed turns.
        speed = 0.3015 * abs(wz) + abs(vy)
        if speed:
            share = 0.3015 * abs(wz) / speed
            if was_stepping:
                share = self.turn_share + np.clip(share - self.turn_share, -0.08, 0.08)
            self.turn_share = share
        turn = self.turn_share

        # Rolling loss is speed-dependent during side steps. The commanded
        # longitudinal velocity and actuator effort limits remain untouched.
        loss = (
            0.062
            + 0.002 * max(0.0, 1.0 - abs(vy) / 0.03)
            + 0.17 * max(0.0, abs(vy) - 0.18)
            - 0.105 * max(0.0, abs(vy) - 0.225)
        )
        error = wz - omega[2]
        rate = wz + 0.4 * error + self.integral * 1.8
        wheels = (vx + loss * self.blend - SIDE * TRACK * rate) * (4 / 3) / WHEEL_RADIUS
        base[12:, 1] = np.clip(wheels, -15.0, 15.0)
        if not turn:
            self.ripple.fill(0.0)
            return base

        # Lower lift and compliant hips during diagonal support transfers.
        phase = (self.phase + DIAGONAL) % 1.0
        lift = (
            0.038
            * np.sin(np.pi * np.maximum(0.0, (phase - 0.55) / 0.45)) ** 2
            * self.blend
        )
        phase = (phase + 0.08) % 1.0
        swing = _smooth((phase - 0.55) / 0.45)
        sweep = np.where(phase < 0.55, 0.275 - phase, 0.55 * (swing - 0.5))
        slow = _smooth(1.0 - abs(wz) / 1.3)
        # Compensate lateral drift during spin-up with a filtered rate.
        # Calibrated on simulated D turns and short arcs, not hardware.
        self.spin += 0.02 * (abs(wz) - self.spin)
        arc = _smooth(abs(vx) / 0.10)
        center = (
            0.15
            + (0.05 - 0.02 * arc) * slow
            + (0.012 + 0.021 * slow) * np.tanh(wz / 0.15)
            - 0.1 * (abs(wz) - self.spin)
        )
        hip = (
            sweep
            * (
                vy
                - center * wz
                + FORE * 0.3015 * ((1.18 + 0.37 * slow) * wz + 2 * self.integral)
            )
            / (0.447 * 1.9)
        )
        support = SIDE * (
            0.065 - 0.04 * arc * slow + 0.04 * np.sin(2 * np.pi * (phase - 0.03))
        )
        feedback = 0.205 * error + self._correction(error)
        target = Q_STAND.copy()
        target[:4] += np.clip(
            hip - self.blend * (support + FORE * feedback), -0.50, 0.50
        )
        angle = np.asarray(q)[:4] - REF
        reach = (0.64 * np.cos(0.79) - lift + SIDE * 0.21279 * np.sin(angle)) / np.cos(
            angle
        )
        bend = np.arccos(np.clip(reach / 0.64, 0.25, 0.94))
        target[4:8] += bend - 0.79
        target[8:12] -= 2 * (bend - 0.79)
        rate = wz + 3.0 * error + (1.8 + 3 * slow) * self.integral
        drive = (
            vx
            + (0.072 - (0.015 - 0.004 * arc) * slow) * self.blend
            - FORE * 0.03 * abs(wz)
        )
        result = targets(target, (drive - SIDE * TRACK * rate) * (4 / 3) / WHEEL_RADIUS)
        result[:4, 3:5] = (415.0, 30.0)
        if turn == 1.0:
            return result
        # Interpolate only the channels affected by the gait.
        base[:, :5] += turn * (result[:, :5] - base[:, :5])
        return base
