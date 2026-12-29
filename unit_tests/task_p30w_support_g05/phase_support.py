"""Isolated analytic experiments. No model loader, optimizer or hardware I/O."""

import numpy as np
from core_v03 import braking, continuous, idle, settling
from core_v03.controller import LOW, MID, YAW_CAP, ROLL, Q_STAND, _smooth


class BrakeSwitch(braking.Controller):
    """At the original braking point in the MRO, before the settling guard."""

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if self.brake == "stock":
            return super().step(omega, gravity, q, dq, command, mode)
        old = self.velocity[2]
        # Same projection order as core_v03.braking, no reverse-scaling of a zero.
        u = continuous.Controller.step(self, omega, gravity, q, dq, command, mode)
        yaw = self.velocity[2]
        if self.spin_mix != 1.0 or self.combined or command[2] * old < 0:
            self.anchor, self.scale = 0.0, 1.0
        elif abs(yaw) < abs(old) or yaw == old == 0.0:
            if not self.anchor and abs(old) > MID:
                self.anchor = abs(old)
                self.mature = _smooth(self.age - 1.0)
            if self.anchor:
                weight = (
                    _smooth((self.anchor - MID) / (YAW_CAP - MID))
                    if self.brake in ("ramp", "mature")
                    else 1.0
                )
                self.scale = 1.0 - weight * (1.0 - abs(yaw) / self.anchor)
        else:
            self.anchor = 0.0
            self.scale = min(1.0, self.scale + 0.08)
        if self.scale < 1.0:
            s = self.scale**2 if self.brake == "early" else self.scale
            if self.brake == "mature":
                s *= 1.0 - self.mature * (1.0 - self.scale)
            u[:12, 0] = Q_STAND[:12] + s * (u[:12, 0] - Q_STAND[:12])
            u[12:, 1] *= self.scale
            self.modified += 1
        return u


class Candidate(idle.Controller, BrakeSwitch):
    """Use only delayed IMU/joints and the current controller state."""

    def __init__(
        self,
        *,
        phase=False,
        guard=False,
        drift="stock",
        brake="stock",
        hip=False,
        slow=False,
        memory="keep",
        yaw_term="stock",
        cadence=None,
    ):
        if drift not in ("stock", "off", "room") or brake not in (
            "stock",
            "early",
            "ramp",
            "mature",
        ):
            raise ValueError("invalid experiment")
        self.cadence = cadence
        self.yaw_term = yaw_term
        self.memory = memory
        self.release, self.protect, self.pitch = phase, guard, slow
        self.comp, self.brake, self.hip = drift, brake, hip
        super().__init__()

    def reset(self):
        super().reset()
        self.mature = self.pitch_hits = 0
        self.track_settle = False
        self.reject_bias = self.early_expiry = self.adjust_hip = 0
        self.pre = np.zeros(4)
        self.bias = 0.0

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        self.stride_floor = 0.0
        if (
            self.cadence
            and self.spin_mix == 1.0
            and not self.combined
            and not vx
            and (
                self.cadence == "unified"
                or (not self.high_rate and max(abs(wz), abs(request)) <= LOW)
            )
        ):
            self.stride_floor = (
                1.0 if self.cadence == "unified" else np.sqrt(self.cadence / YAW_CAP)
            )
            f = f * self.stride_floor / np.sqrt(abs(wz) / YAW_CAP)
        super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        self.pre = u[12:, 1].copy()
        if self.stride_floor and self.slow_mix:
            ratio = np.sqrt(abs(wz) / YAW_CAP)
            f = (
                f
                * (1 + self.slow_mix * (self.stride_floor - 1))
                / (1 + self.slow_mix * (ratio - 1))
            )
        if self.comp == "off":
            return
        if (
            self.memory != "keep"
            and self.slow_mix
            and self.spin_mix == 1.0
            and not self.combined
        ):
            hz = f * (1.0 + self.slow_mix * (np.sqrt(abs(wz) / YAW_CAP) - 1.0))
            if self.memory == "cycle":
                self.drift *= np.exp(-0.02 * hz * self.slow_mix)
            else:
                for i, axis in enumerate("xy"):
                    if axis in self.memory:
                        self.drift[i] *= 1.0 - self.slow_mix
        # Only the lateral hip term uses this state inside _balance. Do not
        # erase accumulated yaw error or alter wheel feedback in _slow.
        prior = self.integral
        if self.slow_mix and self.spin_mix == 1.0 and not self.combined:
            if self.yaw_term == "omit":
                self.integral = 0.0
            elif self.yaw_term == "limit":
                self.integral = np.clip(prior, -abs(wz) / 2, abs(wz) / 2)
        try:
            super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)
        finally:
            self.integral = prior
        if (
            abs(wz) > MID
            and not self.slow_mix
            and self.spin_mix == 1
            and not self.combined
        ):
            self.bias = -blend * self.drift[0] * ROLL
            if self.comp == "room" and np.any(abs(self.pre + self.bias) >= 15.0):
                # No independent clipping of a common correction. Leave yaw alone.
                u[12:, 1] = self.pre
                self.drift[0] = 0.0
                self.reject_bias += 1

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if (
            self.protect
            and self.origin
            and self.spin_mix == 1
            and (self.age > 1.0 or self.protect == "lead")
            and not self.combined
            and (self.high_rate or abs(self.velocity[2]) > MID)
        ):
            self.guarding = True
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        self.pre.fill(0.0)
        self.bias = 0.0
        spin = self.spin_mix == 1 and not self.combined
        u = super().step(omega, gravity, q, dq, command, mode)
        if (
            self.release
            and self.direction
            and mode == "walk"
            and not any(command)
            and not self.blend
            and not any(self.velocity)
            and (self.release == "stance" or self.quiet_frames >= idle.QUIET_TICKS)
        ):
            self._forget()
            self.early_expiry += 1
            self.idle = 0
        if (
            self.pitch
            and self.spin_mix == 1
            and not self.combined
            and not self.high_rate
            and self.slow_mix
        ):
            block = u[4:12]
            ref = continuous.project_calf(
                block, np.asarray(q)[4:12], np.asarray(dq)[4:12]
            )
            self.pitch_hits += int(np.count_nonzero(ref != block[:, 0]))
            block[:, 0] = ref
        if self.blend or any(command) or self.fold:
            self.track_settle = False
        elif spin:
            self.track_settle = True
        full = self.hip is True and (spin or self.spin_mix == 1) and not self.combined
        if (
            (full or (self.hip == "tail" and self.track_settle))
            and mode == "walk"
            and not any(command[:2])
        ):
            goal = settling.hip_reference(u[:4], np.asarray(q)[:4], np.asarray(dq)[:4])
            self.track_settle = bool(np.any(goal != u[:4, 0]))
            self.adjust_hip += int(np.count_nonzero(goal != u[:4, 0]))
            u[:4, 0] = goal
        return u


PAIR = dict(phase=True, guard=True)
FIX = dict(**PAIR, drift="room", brake="ramp")
CONFIG = {
    "base": {},
    "phase": dict(phase=True),
    "guard": dict(guard=True),
    "pair": PAIR,
    "off": dict(drift="off"),
    "room": dict(drift="room"),
    "ramp": dict(brake="ramp"),
    "early": dict(brake="early"),
    "fix": FIX,
    "project": dict(**FIX, hip=True),
}

TAIL = dict(**FIX, hip="tail")
LATE = dict(**TAIL, slow=True)
MATURE = dict(LATE, brake="mature")
CONFIG.update(tail=TAIL, pitch=LATE, mature=MATURE, stance=dict(MATURE, phase="stance"))

CONFIG.update({key: dict(TAIL, memory=key) for key in ("cycle", "x", "y", "xy")})
CONFIG["release"] = dict(TAIL, phase="stance")
CONFIG["local"] = dict(LATE, memory="y")
CONFIG["damped"] = dict(LATE, memory="cycle")

CONFIG.update({key: dict(TAIL, yaw_term=key) for key in ("omit", "limit")})

CONFIG["midclock"] = dict(TAIL, cadence=MID)
CONFIG["fastclock"] = dict(TAIL, cadence=YAW_CAP)

CONFIG["fastguard"] = dict(LATE, cadence=YAW_CAP)
CONFIG["unified"] = dict(TAIL, cadence="unified")
CONFIG["carrier"] = dict(LATE, cadence="unified")
CONFIG["lead"] = dict(CONFIG["carrier"], guard="lead")
