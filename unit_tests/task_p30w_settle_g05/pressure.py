"""Unrestricted-reference pressure comparison in MuJoCo only.

This is NOT the limited angle interface. The base reference slew is preserved.
Actual angular rates may exceed 1.3 rad/s. No transport or policy loader.
"""

import numpy as np
from core_v01.controller import REF
from core_v03.controller import (
    DT,
    FORE,
    SIDE,
    TURNS,
    ROLL,
    TRACK,
    Q_STAND,
    YAW_CAP,
    MID,
    LOW,
    _smooth,
)
from core_v03.continuous import project_calf
from core_v03.settling import hip_reference
from reverse import SLEW, DELAY, yaw_rate, brake_arc
from settle import Transfer, ROOM

H = 0.447
LIVE = YAW_CAP - 4 * SLEW * DT
EPS = 1.0e-9


def coherent(speed, gyro):
    """Overlap when a full-rate right turn is interrupted but not yet stopped."""
    return bool(
        2 * MID < speed < LIVE - EPS
        and -gyro[2] <= YAW_CAP
        and -gyro[2] - speed > np.linalg.norm(gyro[:2])
    )


def differential(u, v):
    w = u[12:, 1]
    diff = SIDE * TRACK * ROLL * v
    w += np.sign(diff) * np.minimum(
        abs(diff), max(0.0, np.min(ROOM - np.sign(diff) * w))
    )


def diagonal(u, omega, q, weight):
    """One control period of vertical velocity compensation in near-stance geometry."""
    length = -0.32 * (np.sin(q[4:8]) + np.sin(q[4:8] + q[8:12])) + FORE * 0.3015
    height = 0.32 * (np.cos(q[4:8]) + np.cos(q[4:8] + q[8:12]))
    a = q[:4] - REF
    width = SIDE * (0.067 + 0.21279 * np.cos(a)) + height * np.sin(a)
    dz = DT * (omega[0] * width - omega[1] * length)
    j = 0.16 * np.cos(a) * (np.sin(q[4:8] + q[8:12]) - np.sin(q[4:8]))
    dk = weight * np.clip(dz / np.minimum(-0.10, j), -0.16, 0.16)
    u[8:12, 0] += dk
    u[4:8, 0] -= 0.5 * dk


class RawTurn(Transfer):
    def reset(self):
        super().reset()
        self.motion_ticks = 0
        self.area_error = self.last_measurement = self.prior_goal = 0.0
        self.stand_brake = self.arm_left = self.trailing = False
        self.last_turn = 0.0
        self.entry_rate = 0.0
        self.stationary = False

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if (
            np.shape(command) != (3,)
            or not np.isfinite(command).all()
            or any(command[:2])
            # The original FIR reaches the immediate binary64 neighbour of 1.3.
            # Preserve its exact reference for paired replay, reject a second ULP.
            or abs(command[2]) > np.nextafter(YAW_CAP, np.inf)
            or mode not in ("walk", "stand")
        ):
            raise ValueError("raw comparison is a pure spin only")
        z = command[2]
        pure = mode == "walk" and not any(self.velocity[:2])
        if z and pure:
            self.last_turn = z
        if z or mode != "walk":
            self.trailing = False
        elif self.velocity[2] < -2 * MID:
            self.trailing = True
        if z or mode != "stand":
            self.stand_brake = False
        elif self.motion_ticks:
            self.stand_brake = True
        if not pure or abs(z) <= MID or z * self.prior_goal < 0:
            self.motion_ticks = 0
        same = (
            self.gap
            and pure
            and abs(z) > MID
            and z * self.previous_request > 0
            and abs(self.previous_request) > MID
        )
        if same:
            self.arm_left = z > 0
            self.entry_rate = abs(self.velocity[2])
            moving = (
                self.entry_rate >= LIVE - EPS
                and self.anchor
                and not self.quiet_frames
                and z * self.velocity[2] > 0
            )
            if moving or z < 0 and coherent(-self.velocity[2], omega):
                # Preserve only the running oscillator. The already executed
                # zeros, sensor history, accepted velocity and MIT queue stay.
                self.motion_ticks = 1
                self.area_error = 0.0
                self.gap = 0
        u = super().step(omega, gravity, q, dq, command, mode)
        if self.motion_ticks:
            rate = yaw_rate(omega, gravity)
            if self.motion_ticks > 1:
                self.area_error += DT * (
                    self.prior_goal - 0.5 * (self.last_measurement + rate)
                ) - DELAY * (rate - self.last_measurement)
            self.last_measurement = rate
            self.prior_goal = z
            t = self.motion_ticks * DT * TURNS[int(np.sign(z))][0]
            self.motion_ticks += 1
            speed = self.velocity[2]
            share = _smooth(t - 1.0) * _smooth((abs(speed) - MID) / (YAW_CAP - MID))
            differential(u, -1.8 * share * (self.area_error - brake_arc(speed)))
        if self.stand_brake:
            differential(u, 6.0 * omega[2])
            u[4:12, 0] = project_calf(u[4:12], q[4:12], dq[4:12])
        if self.arm_left:
            u[:4, 0] = hip_reference(u[:4], q[:4], dq[:4])
            if z < 0 or (not z and not self.blend):
                self.arm_left = False
        if self.trailing and pure and abs(self.velocity[2]) < 0.9 - 1e-8:
            gain = 1.0 - _smooth((abs(self.velocity[2]) - MID) / (0.9 - MID))
            differential(u, 3.0 * gain * omega[2])
            u[:4, 0] += gain * (-gravity[1] + omega[0] / np.sqrt(9.81 / H)) * 0.5
            self._guard(u, q, dq)
        if self.active and not self.ramped:
            self._catch(u, omega, gravity, q, dq)
        if self.last_turn > MID and not z and mode == "stand":
            u[:4, 0] += 0.5 * _smooth(self.blend) * omega[0] * np.sqrt(H / 9.81)
            u[:4, 0] = hip_reference(u[:4], q[:4], dq[:4])
        return u

    @staticmethod
    def _guard(u, q, dq):
        u[:4, 0] = hip_reference(u[:4], q[:4], dq[:4])
        u[4:12, 0] = project_calf(u[4:12], q[4:12], dq[4:12])

    def _catch(self, u, omega, gravity, q, dq):
        gain = 1.0 - _smooth(self.age - 1.0)
        tau = np.sqrt(H / 9.81)
        if self.entry_rate <= MID:
            roll = (
                -gravity[1]
                if self.entry_rate < 1.0e-8
                else -gravity[1] + tau * omega[0]
            )
            u[:4, 0] += 0.5 * gain * roll
        dw = gain * ROLL * H / tau * (gravity[0] + tau * omega[1])
        w = u[12:, 1]
        w += np.clip(dw, -ROOM - w.min(), ROOM - w.max())
        self._guard(u, q, dq)

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        direct = self.active and not self.ramped
        if self.edge:
            self.stationary = direct and abs(self.velocity[2]) < 1.0e-8
        if direct and self.stationary:
            self.rested = True
            self.profile = "paced"
        old = self.velocity[2]
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if (
            mode == "walk"
            and self.velocity[2] < -2 * MID
            and self.spin_mix == 1.0
            and not self.combined
        ):
            speed = abs(self.velocity[2])
            a = self.anchor or abs(old)
            braking = not command[2] and a > MID
            ratio = (
                1.0 - _smooth((a - MID) / (YAW_CAP - MID)) * (1.0 - speed / a)
                if braking
                else min(1.0, self.scale + 0.08)
            )
            if braking or self.motion_ticks and ratio < 1.0:
                share = _smooth((speed - 2 * MID) / (YAW_CAP - 3 * DT * SLEW - 2 * MID))
                correction = share * (1.0 / ratio - 1.0)
                u[:12, 0] += correction * (u[:12, 0] - Q_STAND[:12])
                u[12:, 1] *= 1.0 + correction
        if self.active and self.stationary:
            diagonal(u, omega, q, 1.0 - _smooth(self.age - 1.0))
        return u

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        if self.active and not self.ramped:
            self.drift.fill(0.0)
        super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)
