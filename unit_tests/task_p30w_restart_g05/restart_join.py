"""Simulation-only continuous rest memory and restart response."""

import numpy as np
from core_v03.controller import TURNS, DT, YAW_CAP, MID, _smooth
from core_v03 import continuous, settling
from phase_support import Candidate, CONFIG

VARIANTS = {
    "split": (True, "split", False),
    "paced": (True, "paced", False),
    "forecast": (True, "paced", False),
    "carry": (True, "paced", False),
    "bridge": (True, "paced", False),
    "settled": (True, "paced", False),
    "weighted": (True, "weighted", False),
    "root": (True, "root", False),
    "ratio": (True, "ratio", False),
    "linear": (True, "linear", False),
    "surge": (True, "surge", False),
    "carrier": (False, "raw", False),
    "phase": (True, "raw", False),
    "ramp_only": (False, "cycle", False),
    "cycle": (True, "cycle", False),
    "shaped": (True, "filter", False),
    "spring": (True, "raw", True),
    "both": (True, "filter", True),
}


def rest_phase(offset, age, hz):
    # Project the remembered phasor onto the tangent at neutral. The
    # sensitivity at zero offset is one and both sides of the wrap agree.
    weight = 1.0 - _smooth(age * DT * hz)
    return weight * np.sin(2 * np.pi * offset) / (2 * np.pi)


class Join(Candidate):
    def __init__(self, name="carrier"):
        self.name = name
        self.fade, self.profile, self.spring = VARIANTS[name]
        super().__init__(**dict(CONFIG["carrier"], phase=not self.fade))

    def reset(self):
        super().reset()
        self.gap = 0
        self.previous_request = 0.0
        self.restarting = False
        self.start_ticks = 0
        self.start_dir = 0
        self.command_in = 0.0
        self.command_ref = 0.0
        self.forecast = set()
        self.turn_tail = False
        self.tail_changes = 0
        self.spring_changes = 0
        self.surge = 0.0
        self.lag = 0.0

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        start = not self.blend
        direction = self.direction
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if (
            self.fade
            and start
            and direction
            and self.direction
            and self.origin
            and self.offset
        ):
            self.offset = rest_phase(self.offset, self.gap, TURNS[direction][0])
            self.elapsed = (self.age + self.offset) % 1.0
        if start or not self.origin or self.origin != direction:
            self.lag = 0.0
        # With a nonzero offset the parent returns to age + correction
        # after one cycle. Keep the acquired lag through that handover.
        if (
            self.profile in ("split", "paced")
            and self.lag
            and self.offset
            and self.age > 1.0
        ):
            self.angle = (self.angle - self.lag) % 1.0
            self.elapsed = (self.elapsed - self.lag) % 1.0
        if (
            self.restarting
            and self.profile in ("root", "ratio", "weighted", "split", "paced")
            and self.origin
            and self.age <= 1.0
            and self.spin_mix == 1.0
            and command[2]
            and (self.high_rate or abs(command[2]) > MID)
        ):
            ratio = min(1.0, abs(self.velocity[2] / command[2]))
            shift = 1.0 - (
                np.sqrt(ratio) if self.profile in ("root", "paced") else ratio
            )
            if self.profile in ("weighted", "split", "paced"):
                shift *= self.surge
            self.lag += shift * DT * TURNS[self.origin][0]
            self.angle = (self.angle - shift * DT * TURNS[self.origin][0]) % 1.0
            self.elapsed = self.angle
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        cmd = np.asarray(command, dtype=float)
        if (
            cmd.shape != (3,)
            or not np.isfinite(cmd).all()
            or abs(cmd[2]) > YAW_CAP + 1e-7
        ):
            raise ValueError("invalid mode or request")
        z = cmd[2]
        self.command_in = self.command_ref = z
        pure = mode == "walk" and not any(cmd[:2]) and not any(self.velocity[:2])
        if pure and z:
            self.forecast.clear()
            self.turn_tail = True
        elif not pure and (mode != "stand" or any(cmd) or any(self.velocity[:2])):
            self.turn_tail = False
        if not pure:
            self.gap = 0
            self.previous_request = 0.0
            self.restarting = False
        elif z:
            if self.gap:
                can_start = not self.blend or (
                    self.name in ("bridge", "carry", "forecast") and not self.origin
                )
                self.restarting = bool(
                    self.previous_request and not any(self.velocity) and can_start
                )
                self.start_dir = int(np.sign(z))
                self.start_ticks = 0
                self.surge = _smooth((abs(z) - 5 * DT) / (YAW_CAP - 5 * DT))
                if self.profile in ("split", "paced"):
                    self.surge = _smooth((-z - MID) / (YAW_CAP - MID))
                    if self.name == "bridge":
                        self.surge *= _smooth(1.0 - self.blend)
            if self.restarting and z * self.start_dir <= 0:
                self.restarting = False
            if self.restarting:
                self.start_ticks += 1
                hz = TURNS[self.start_dir][0]
                if self.profile in ("linear", "surge", "cycle", "filter"):
                    progress = self.start_ticks * (
                        1.0 / 19.0 if self.profile == "filter" else DT * hz
                    )
                    bound = YAW_CAP * (
                        min(1.0, progress)
                        if self.profile == "linear"
                        else _smooth(progress)
                    )
                    if self.profile == "surge":
                        bound += (YAW_CAP - bound) * (1.0 - self.surge)
                    self.command_ref = np.clip(z, -bound, bound)
                    command = (0.0, 0.0, self.command_ref)
        else:
            self.restarting = False
        out = super().step(omega, gravity, q, dq, command, mode)
        if pure and z:
            self.previous_request = z
            self.gap = 0
        elif pure and self.previous_request:
            self.gap += 1
        if self.restarting and self.spring and self.age <= 1.0 and self.high_rate:
            # Pitch drives have zero transport lag. Predict current position
            # using the age of the joint sample, and bound static demand.
            block = out[4:12]
            goal, v, ff, kp, kd, limit = block.T
            speed = dq[4:12]
            center = q[4:12] + 0.002 * speed + (kd * (speed - v) - ff) / kp
            radius = limit / kp
            projected = np.clip(goal, center - radius, center + radius)
            self.spring_changes += int(np.count_nonzero(goal != projected))
            goal[:] = projected
        if (
            self.name in ("settled", "carry", "bridge", "forecast")
            and mode == "stand"
            and self.turn_tail
            and not any(cmd)
            and not self.fold
        ):
            # Same joint reference intervals as the walk guard. No change to
            # mode, torque caps, gains or the (already queued) past commands.
            for span, guard in (
                (slice(4), settling.hip_reference),
                (slice(4, 12), continuous.project_calf),
            ):
                block = out[span]
                if self.name == "forecast" and span.stop not in self.forecast:
                    age = 0.006 if span.stop == 4 else 0.002
                    vel = np.asarray(dq)[span]
                    pos = np.asarray(q)[span] + vel * age
                    qr, vr, ff, kp, kd, cap = block.T
                    if np.all(abs(ff + kp * (qr - pos) + kd * (vr - vel)) < cap):
                        continue
                    self.forecast.add(span.stop)
                projected = guard(block, np.asarray(q)[span], np.asarray(dq)[span])
                self.tail_changes += int(np.count_nonzero(block[:, 0] != projected))
                block[:, 0] = projected
            if self.quiet_frames >= 10:
                self.turn_tail = False
        return out
