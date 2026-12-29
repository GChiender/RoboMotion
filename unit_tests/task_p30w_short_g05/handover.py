"""Offline variants of a turn handover. Never modify the external requests."""

import numpy as np
from restart_join import Join
from core_v03.controller import SIDE, ROLL, TRACK
from core_v03.controller import TURNS, Q_STAND
from core_v03.controller import MID, YAW_CAP, DT, _smooth


class Handover(Join):
    def __init__(self, label="new"):
        self.label = label
        self.options_base = set(
            ("clear+clock+pi" if label == "new" else label).split("+")
        )
        self.features = self.options_base
        super().__init__("forecast")

    def reset(self):
        super().reset()
        self.takeover = False
        self.rising = False
        self.right = False
        self.options = ("tau",)
        self.resume = 0.0
        self.high = 0.0
        self.heading = 0.0
        self.growing = False
        self.last = Q_STAND[:12].copy()
        self.raw = self.last.copy()

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        pure = (
            mode == "walk"
            and np.shape(command) == (3,)
            and not any(command[:2])
            and not any(self.velocity[:2])
        )
        z = command[2] if pure else 0.0
        self.rising = bool(pure and z and self.gap and self.previous_request)
        if not z or z * self.start_dir < 0:
            self.takeover = False
        if self.rising:
            self.features = self.options_base
            if "state" in self.features:
                policy = set("clear clock pi scale blend selected pass hold".split())
                if self.quiet_frames:
                    policy.add("pitch" if abs(z) <= 5 * DT else "takeoff")
                else:
                    policy.add("yaw")
                    if abs(z) <= 5 * DT:
                        policy.update(("pitch", "slew"))
                    else:
                        policy.add("rate")
                self.features = policy
            self.right = z < 0
            self.takeover = bool(self.right and self.velocity[2] <= 1e-8)
            if "selected" in self.features:
                self.takeover &= self.high > MID and self.previous_request < 0
            if "pass" in self.features and self.anchor and self.scale + 0.08 >= 1.0:
                self.takeover = False
            self.high = 0.0
            self.heading = 0.0
            self.resume = self.scale
            if self.takeover:
                f = self.features
                self.growing = abs(z) <= 5 * DT
                self.profile = "split" if "linear" in f else "paced"
                if "selected" in f:
                    self.profile = "paced"
                if "takeoff" in f and not self.growing:
                    self.profile = "split"
                if "retain" in f:
                    self.blend = self.scale * self.blend
                if "cold" in f:
                    self.ripple.fill(0.0)
                    self.spin = 0.0
                if "clear" in f:
                    self._forget()
                if "pi" in f:
                    self.integral = 0.0
                if "clock" in f:
                    self._clock_reset()
                if "scale" in f:
                    self.anchor, self.scale = 0.0, 1.0
                if "blend" in f:
                    self.blend = 0.0
        if pure and z:
            self.high = max(self.high, abs(z))
        elif not pure:
            self.high = 0.0
        u = super().step(omega, gravity, q, dq, command, mode)
        self.last = u[:12, 0].copy()
        if self.takeover:
            f = self.features
            rate = self.velocity[2]
            self.heading += DT * (rate - omega[2])
            if f.intersection(("yaw", "lagged", "wheel")):
                hz = TURNS[-1][0]
                err = self.heading - (rate * 0.25 / hz if "lagged" in f else 0.0)
                k = 1.8 if "wheel" not in f else hz
                gain = _smooth(self.age - 1) * _smooth((-rate - MID) / (YAW_CAP - MID))
                corr = -SIDE * TRACK * ROLL * gain * k * err
                room = np.min(15.0 - np.sign(corr) * u[12:, 1])
                u[12:, 1] += np.sign(corr) * np.minimum(abs(corr), room)
        return u

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if (
            self.takeover
            and self.rising
            and (
                "clock" in self.features
                or ("eps" in self.features and abs(self.velocity[2]) < 1e-8)
            )
        ):
            self.restarting = True
        f = self.features
        saved = self.decay[-1]
        if self.takeover and (
            "hold" in f
            or ("holdstep" in f and not self.growing)
            or ("holdramp" in f and self.growing)
        ):
            self.decay[-1] = 0.0
        try:
            u = super()._analytic(omega, gravity, q, dq, command, mode)
        finally:
            self.decay[-1] = saved
        if self.takeover:
            for policy in (
                "rate",
                "age",
                "slip",
                "energy",
                "stride",
                "handover",
                "half",
                "peak",
                "cushion",
            ):
                if policy in f:
                    from impact.lift import correct_lift

                    correct_lift(self, u, omega, q, policy)
        if (
            self.takeover
            and not self.growing
            and self.features.intersection(("takeoff", "arc", "cubic", "earlyfoot"))
        ):
            from impact.lift import correct_lift

            correct_lift(
                self,
                u,
                omega,
                q,
                "cubic" if "cubic" in f else "early" if "earlyfoot" in f else "takeoff",
            )
        if (
            self.takeover
            and self.growing
            and self.origin
            and self.age <= 1
            and command[2]
        ):
            f = self.features
            if "sqrt" in f or "prop" in f or "slew" in f:
                r = min(1.0, abs(self.velocity[2]) / YAW_CAP)
                if "slew" in f:
                    r = min(
                        1.0,
                        abs(self.velocity[2]) / min(YAW_CAP, 5 * DT * self.start_ticks),
                    )
                shift = 1.0 - (np.sqrt(r) if "sqrt" in f or "slew" in f else r)
                self.lag += shift * DT * TURNS[self.origin][0]
                self.angle = (self.angle - shift * DT * TURNS[self.origin][0]) % 1.0
                self.elapsed = self.angle
            if "fade" in f or "legs" in f or "ramp" in f:
                t = _smooth(self.age if "ramp" in f else self.blend)
                u[:12, 0] = Q_STAND[:12] + t * (u[:12, 0] - Q_STAND[:12])
                if "legs" not in f:
                    u[12:, 1] *= t
        if self.takeover:
            f = self.features
            if "selected" in f and not self.growing:
                f = f.difference(("hip", "pitch", "all", "early", "carry"))
            if f.intersection(("hip", "pitch", "all", "early", "carry")):
                s = (
                    slice(0, 4)
                    if "hip" in f
                    else slice(4, 12)
                    if "pitch" in f
                    else slice(12)
                )
                h = 1.0 - _smooth(2 * self.age - 1.0) if "early" in f else 1.0
                if "lag" in f:
                    h = 1.0 - 2 * 0.002 / DT
                if "dash" in f:
                    h = 2 * DT / (DT + 17.0 / 700.0)
                if "start" in f:
                    h = 1.0 - _smooth(self.age - 1.0)
                prev = self.last if "carry" in f else self.raw
                raw = u[:12, 0].copy()
                u[s, 0] = u[s, 0] + 0.5 * h * (prev[s] - u[s, 0])
                self.raw = raw
            if self.age <= 1.0 and f.intersection(
                ("soft", "damp", "velocity", "softpair", "float", "toe")
            ):
                vel = np.maximum(0.0, dq[8:12])
                delta = vel * (
                    17.0 / 700.0 if "damp" in f else DT if "velocity" in f else DT / 2
                )
                if "float" in f:
                    delta *= np.clip(
                        (Q_STAND[8:12] - q[8:12]) / (2 * 0.038 / 0.447), 0.0, 1.0
                    )
                if "toe" in f:
                    delta = np.maximum(0.0, u[8:12, 0] - self.last[8:12]) * 0.5
                u[8:12, 0] -= delta
                if "softpair" in f:
                    u[4:8, 0] += 0.5 * delta
            if "reach" in f:
                from reach import soften

                soften(u, q, dq, self.age, f)
            if self.growing and "lead" in f and self.age <= 1.0:
                self.guarding = True
        else:
            self.raw = u[:12, 0].copy()
        return u
