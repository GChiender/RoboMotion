"""Offline perturbation of V0.2's first-swing arc, with all V0.3 safeguards retained."""

import numpy as np
from core_v01.controller import REF, SIDE, TRACK
from core_v02.controller import DIAGONAL
from core_v03.controller import (
    MID,
    YAW_CAP,
    _smooth,
    TURNS,
    DT,
    H,
    harmonics,
    ROLL,
    split,
)
from restart_join import Join


def correct_lift(c, u, omega, q, policy, *, rate_scale=False, rear_only=False):
    """Replace only the v0.2 lift term, before the inherited joint reference guards.

    For "takeoff" with c.options containing "tau", compress the sin² swing
    into a fraction 1 - (B/K) f / 0.45 of the original arc. B/K is a local
    impedance time scale, not a measured motor latency. It defines a flat
    touchdown interval in phase, not a guaranteed real-time contact delay.
    The command, angular slew, MIT stiffness, damping and limits are untouched.
    """
    if not (
        c.restarting
        and c.origin == -1
        and c.high_rate
        and c.age <= 1.0
        and c.spin_mix == 1
        and not c.combined
    ):
        return
    wz = abs(c.velocity[2])
    share = c.turn_share
    gain = min(_smooth((wz - MID) / (YAW_CAP - MID)) * share, _smooth(2 * c.age - 1))
    scale = min(1.0, wz / max(abs(omega[2]), 0.15))
    actual = (1.0 + share * (scale - 1.0)) * (1.0 - gain) * (1.0 - c.slow_mix)
    # Recover the inherited v0.2 inverse kinematic solution. No model or force used at runtime.
    phase = (c.phase + DIAGONAL) % 1.0
    swing = np.maximum(0.0, (phase - 0.55) / 0.45)
    lift = 0.038 * np.sin(np.pi * swing) ** 2 * c.blend
    angle = q[:4] - REF

    def bend(h):
        reach = (0.64 * np.cos(0.79) - h + SIDE * 0.21279 * np.sin(angle)) / np.cos(
            angle
        )
        return np.arccos(np.clip(reach / 0.64, 0.25, 0.94))

    if policy == "age":
        weight = _smooth(c.age)
    elif policy == "handover":
        weight = _smooth(2 * c.age - 1)
    elif policy == "half":
        weight = _smooth(2 * c.age)
    elif policy == "rate":
        weight = wz / YAW_CAP
    elif policy == "energy":
        weight = (wz / YAW_CAP) ** 2
    elif policy == "slip":
        weight = min(1.0, abs(omega[2]) / YAW_CAP)
    elif policy == "stride":
        weight = np.sqrt(wz / YAW_CAP)
    elif policy == "blend":
        weight = c.blend
    elif policy in ("minjerk", "cubic", "early", "late", "zerojerk"):
        # Cubic and minimum jerk half-arcs preserve zero velocities at lift
        # and touchdown. Beta(3,4) and (4,3) move the apex, retaining C1.
        half = 2 * np.minimum(swing, 1.0 - swing)
        if policy == "cubic":
            shape = _smooth(half)
        elif policy == "minjerk":
            shape = half**3 * (10 + half * (-15 + 6 * half))
        else:
            a, b = {"early": (2, 3), "late": (3, 2), "zerojerk": (3, 3)}[policy]
            shape = (swing * (a + b) / a) ** a * ((1.0 - swing) * (a + b) / b) ** b
        weight = np.divide(
            shape,
            np.sin(np.pi * swing) ** 2,
            out=np.ones(4),
            where=(swing > 0) & (swing < 1),
        )
    elif policy in ("lead", "peak", "takeoff", "causal", "cushion"):
        # Advance part of the descent while preserving zero velocity at the endpoints.
        # Motor settling B/K vs a full command hold or its zero-order centroid.
        period = (
            u[10, 4] / u[10, 3]
            if "tau" in c.options
            else 0.5 * DT
            if "centroid" in c.options
            else DT
        )
        delay = period * TURNS[c.origin][0] / 0.45
        if policy == "lead":
            progress = swing + 4 * delay * swing * (1 - swing)
        elif policy == "peak":
            progress = np.where(
                swing < 0.5 - delay,
                0.5 * swing / (0.5 - delay),
                1.0 - 0.5 * (1.0 - swing) / (0.5 + delay),
            )
        elif policy == "takeoff":
            progress = np.minimum(1.0, swing / (1.0 - delay))
        elif policy == "causal":
            progress = swing + delay * swing * (1.0 - swing)
        else:
            progress = swing + delay * np.sin(np.pi * swing)
        shape = np.sin(np.pi * progress) ** 2
        weight = np.divide(
            shape,
            np.sin(np.pi * swing) ** 2,
            out=np.ones(4),
            where=(swing > 0) & (swing < 1),
        )
    elif policy == "none":
        return
    else:
        raise KeyError(policy)
    if rate_scale:
        weight = weight * (wz / YAW_CAP)
        if rear_only:
            weight = np.where(np.arange(4) == 2, weight, wz / YAW_CAP)
    delta = actual * (bend(lift * weight) - bend(lift))
    u[4:8, 0] += delta
    u[8:12, 0] -= 2.0 * delta
    c.endpose = u[:12, 0].copy()


class Lift(Join):
    """Paired ablations from forecast. Experimental options are isolated here.

    hold suppresses right-turn yaw-integrator decay during the restart.
    linear uses the existing speed-ratio phase advance instead of its square
    root. The terminal keyword identifies the v0.2 swing shape.
    """

    def __init__(self, variant):
        parts = variant.split("_")
        self.variant = parts[-1]
        self.options = parts
        super().__init__("forecast")
        if "linear" in parts:
            self.profile = "split"

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        theta = self.angle if self.origin else 0.0
        old = self.velocity[2]
        d = self.decay[-1]
        if self.restarting and command[2] < 0 and "hold" in self.options:
            self.decay[-1] = 0.0
        try:
            u = super()._analytic(omega, gravity, q, dq, command, mode)
        finally:
            self.decay[-1] = d
        if self.restarting and self.origin == -1 and command[2]:
            if self.start_ticks == 1:
                self.yaw_error = 0.0
            self.yaw_error += DT * (self.velocity[2] - omega[2])
        correct_lift(self, u, omega, q, self.variant)
        if (
            self.restarting
            and self.origin == -1
            and self.spin_mix == 1
            and not self.combined
            and self.age <= 1
            and command[2]
            and self.surge
            and "integral" in self.options
        ):
            # Exact integration across the original linear slew, instead of a
            # right-endpoint gait increment. First-cycle right turn only.
            f = TURNS[-1][0]
            d = min(1.0, abs(self.velocity[2] - old) / (5 * DT))
            a, b = (min(1.0, abs(v / command[2])) for v in (old, self.velocity[2]))
            if b > a:
                if self.profile == "split":
                    correction = 0.5 * (b - a)
                else:
                    correction = np.sqrt(b) - (2.0 / 3.0) * (b**1.5 - a**1.5) / (b - a)
                shift = correction * self.surge * d * DT * f
                self.lag += shift
                self.angle = (self.angle - shift) % 1.0
                self.elapsed = self.angle
        if (
            self.restarting
            and self.origin == -1
            and self.spin_mix == 1
            and not self.combined
            and self.age > 0.5
            and abs(self.velocity[2]) > MID
        ):
            # Integrate leg harmonics over a symmetric support window. Pitch
            # and hip windows scaled by the live damping-to-stiffness ratios.
            f, w = TURNS[-1]
            tau = u[:12, 4] / u[:12, 3]
            gain = min(
                _smooth((abs(self.velocity[2]) - MID) / (YAW_CAP - MID))
                * self.turn_share,
                _smooth(2 * self.age - 1),
            )
            if (
                "yaw" in self.options
                or "match" in self.options
                or "sum" in self.options
            ):
                # Estimate future yaw error over one gait period using only
                # already accepted commands and delayed gyro samples.
                if "sum" in self.options:
                    delta = self.yaw_error * 1.8 - self.integral * 1.8
                elif "yaw" in self.options:
                    delta = self.yaw_error * f - self.integral * 1.8
                else:
                    delta = self.integral * (f - 1.8)
                target = u[12:, 1] - gain * SIDE * TRACK * ROLL * split(w) * delta
                if (abs(target) < 15.0).all():
                    u[12:, 1] = target
            active = next(
                (n for n in ("ankle", "pitch", "hip", "leg") if n in self.options), None
            )
            if active:
                idx = {
                    "ankle": slice(8, 12),
                    "pitch": slice(4, 12),
                    "hip": slice(4),
                    "leg": slice(12),
                }[active]
                if "lag" in self.options:
                    # symmetric compensation of a one-pole motor response
                    attenuation = 1.0 / np.sqrt(
                        1.0 + (tau[None, :] * f * H[:, None]) ** 2
                    )
                else:
                    attenuation = np.sinc(
                        2 * tau[None, :] * f * np.arange(1, 4)[:, None]
                    )
                v = harmonics(w[:, :12], theta)
                k = w[:, :12].copy()
                k[1:4] *= attenuation
                k[4:] *= attenuation
                delta = harmonics(k, theta) - v
                u[idx, 0] += gain * delta[idx]
                self.endpose = u[:12, 0].copy()
        return u
