"""Bounded, phase-conditioned simulation gait with no factory policy or live I/O."""

from pathlib import Path
import json
import hashlib
import numpy as np
from core_v01.controller import Q_STAND, DT, FORE, SIDE, TRACK, WHEEL_RADIUS, _smooth
from core_v02.controller import Controller as Base, DIAGONAL
from .odometry import rolling, sweep


def load_turns():
    raw = Path(__file__).with_name("wave.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "4ee56ffc4c7f816bec2f31a4fa33f81bad75e0740ee6481a587e756dd29a2703"
    ):
        raise ValueError("calibration digest mismatch")
    data = json.loads(raw)
    out = {}
    for sign, k in [(1, "left"), (-1, "right")]:
        w = np.array(data[k]["coeff"])
        f = data[k]["hz"]
        if w.shape != (7, 16) or not np.isfinite(w).all() or not (0 < f < 0.5 / DT / 3):
            raise ValueError("turn calibration")
        w.flags.writeable = False
        out[sign] = (f, w)
    return out


TURNS = load_turns()
H = 2 * np.pi * np.arange(1, 4)


def align(w):
    calf_min = 0.5 - np.angle(w[1, 8:12] - 1j * w[4, 8:12]) / (2 * np.pi)
    return np.angle(np.exp(2j * np.pi * (0.775 - DIAGONAL - calf_min)).mean()) / (
        2 * np.pi
    )


OFF = {s: align(w) for s, (_, w) in TURNS.items()}
FLIP = np.arange(16) ^ 1


def mirror(w):
    c = w[:, FLIP].copy()
    c[:, :4] *= -1
    c[0, :4] += Q_STAND[:4] + Q_STAND[FLIP[:4]]
    return c


def symmetric():
    w = TURNS[1][1]
    r = mirror(TURNS[-1][1])
    # Align the first harmonic of the 12 legs by a single phase rotation.
    a, b = [z[1:4] - 1j * z[4:] for z in (w, r)]
    phi = np.angle(a[0, :12] @ b[0, :12].conj())
    c = 0.5 * (a + np.exp(1j * phi * np.arange(1, 4))[:, None] * b)
    x = np.vstack(((w[0] + r[0]) * 0.5, c.real, -c.imag))
    return {1: x, -1: mirror(x)}


BOTH = symmetric()


YAW_CAP = 1.3
LOW = 0.18
MID = 0.36
ROLL = (4 / 3) / WHEEL_RADIUS


def split(w):
    """Unit mean on each side. Do not apply the turning ratio to forward speed."""
    a = abs(w[0, 12:])
    return 2 * a / (a + np.roll(a, 2))


def harmonics(w, angle):
    p = angle * H
    return np.cos(p) @ w[1:4] + np.sin(p) @ w[4:]


def trims():
    raw = Path(__file__).with_name("trim.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "7b476a5df3460faeeffdeb7ce3015a2cb74f35af848a2328e2e3a395cfed12e2"
    ):
        raise ValueError("turn trim digest mismatch")
    data = json.loads(raw)
    values = {s: data[key]["decay_per_s"] for s, key in ((1, "left"), (-1, "right"))}
    if not all(0 <= v <= TURNS[k][0] for k, v in values.items()):
        raise ValueError("trim out of range")
    return values


class Controller(Base):
    """Only use the turn templates on a pure spin started at rest."""

    def __init__(self, stage="full"):
        if stage not in (
            "no_drift",
            "old",
            "clock",
            "wheel_only",
            "leg_only",
            "integral",
            "cycle",
            "full",
        ):
            raise ValueError(stage)
        self.stage = stage
        if stage == "integral":
            self.decay = {s: 0.0 for s in TURNS}
        elif stage == "cycle":
            self.decay = {s: v[0] for s, v in TURNS.items()}
        elif stage == "old":
            self.decay = {}
        else:
            self.decay = trims()
        super().__init__()

    def reset(self):
        super().reset()
        self.spin_mix = 0.0
        self.shaped_positions = np.zeros(16, dtype=int)
        self.high_rate = False
        self.combined = False
        self.endpose = None
        self._clock_reset()

    def _clock_reset(self):
        self.origin = 0
        self.slow_angle = 0.0
        self.angle = 0.0
        self.age = 0.0
        self.fast = 0.0
        self.slow_mix = 0.0
        self.drift = np.zeros(2)

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = self._analytic(omega, gravity, q, dq, command, mode)
        if self.stage == "old":
            return u
        if not self.blend:
            self.high_rate = self.combined = False
        else:
            self.high_rate |= bool(abs(self.velocity[2]) > MID or abs(command[2]) > MID)
            self.combined |= bool(any(command[:2]) or any(self.velocity[:2]))
        if self.high_rate and self.combined:
            # Only the eight no-delay pitch axes. Compare spring demand to the
            # available effort, reserving 2 ms of travel for encoder age.
            # MuJoCo still applies damping and counts actual saturation.
            block = u[4:12]
            kp, _, limit = block[:, 3:].T
            vel = np.asarray(dq)[4:12]
            pos = np.asarray(q)[4:12]
            margin = kp * 0.002 * abs(vel)
            bound = np.maximum(0.0, limit - margin) / kp
            goal = np.clip(block[:, 0], pos - bound, pos + bound)
            self.shaped_positions[4:12] += goal != block[:, 0]
            block[:, 0] = goal
        return u

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if (
            self.stage == "old"
            or np.shape(command) != (3,)
            or not np.isfinite(command).all()
        ):
            return super().step(omega, gravity, q, dq, command, mode)
        # Latch a mixed maneuver on V0.2 until the next stand. Fade out any
        # previous full-spin contribution if a translation request arrives.
        mixed = bool(np.any(command[:2]) or np.any(self.velocity[:2]))
        mix = self.spin_mix
        if mixed:
            mix = max(0.0, mix - 0.08)
        elif not self.blend and command[2]:
            mix = 1.0
        old_phase = self.phase
        wz = self.velocity[2] + np.clip(command[2] - self.velocity[2], -5 * DT, 5 * DT)
        if mix == 1 and abs(wz) > 1e-8:
            sign = int(np.sign(wz))
            clock = self.angle if sign == self.origin else 0.0
            # Parent advances the legacy clock by 1.9 Hz after input validation.
            self.phase = (clock + OFF[sign] - 1.9 * DT) % 1.0
        try:
            u = super().step(omega, gravity, q, dq, command, mode)
        except ValueError:
            self.phase = old_phase
            raise
        self.spin_mix = mix if self.blend else 0.0
        if not self.spin_mix:
            self._clock_reset()
            self.endpose = None
            return u
        vx, vy, wz = self.velocity
        if abs(wz) < 1e-8:
            self._clock_reset()
            if self.endpose is not None and not vy:
                u[:12, 0] = Q_STAND[:12] + _smooth(self.blend) * (
                    self.endpose - Q_STAND[:12]
                )
                u[12:, 1] = np.clip(
                    (vx + SIDE * TRACK * 3 * omega[2] * self.blend) * ROLL, -15, 15
                )
            return u
        before = u.copy() if mix < 1.0 else None
        sign = 1 if wz > 0 else -1
        if sign != self.origin:
            self._clock_reset()
            self.origin = sign
        f, w = TURNS[sign]
        wave = w[0] + harmonics(w, self.angle)
        self.angle = (self.angle + DT * f) % 1.0
        self.age += DT * f
        spin = self.turn_share
        handover = _smooth((self.age - 0.5) / 0.5)
        err = wz - omega[2]
        scale = min(1.0, abs(wz) / max(abs(omega[2]), 0.15))
        u[:12, 0] += spin * (1 - scale) * (Q_STAND[:12] - u[:12, 0])
        legs = self.stage not in ("wheel_only", "clock")
        wheels = self.stage not in ("leg_only", "clock")
        theta = self.slow_angle
        self._slow(u, wz, vx, command[2], f, err, handover, legs, wheels)
        gain = min(_smooth((abs(wz) - MID) / (YAW_CAP - MID)) * spin, handover)
        if gain:
            self.integral *= np.exp(-DT * self.decay[sign] * gain * mix)
            if legs:
                ripple = np.real(self.ripple @ np.exp(1j * (self.phase * H + 0.6)))
                # Lateral displacement at each hip over half a gait cycle.
                wave[:4] -= FORE * (0.3015 / 0.447) / (2 * f) * (err + ripple)
                u[:12, 0] += gain * (wave[:12] - u[:12, 0])
            if wheels:
                fb = 3 * err + 1.8 * self.integral
                target = wave[12:] + (vx - split(w) * SIDE * TRACK * fb) * ROLL
                u[12:, 1] = np.clip(u[12:, 1] + gain * (target - u[12:, 1]), -15, 15)
        if self.stage == "full":
            self._balance(u, omega, gravity, q, dq, f, wz, theta, mix * handover)
        if before is not None:
            u = before + mix * (u - before)
        self.endpose = u[:12, 0].copy()
        return u

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        # Integrate the estimated slip per gait cycle, in body axes. Commands
        # are unchanged. Limit the correction by the local spin speed.
        stride = np.sqrt(abs(wz) / YAW_CAP)
        freq = f * (1 + self.slow_mix * (stride - 1))
        self.drift += DT * freq * rolling(omega, gravity, q, dq)
        self.drift = np.clip(self.drift, -TRACK * abs(wz), TRACK * abs(wz))
        active = blend * _smooth(abs(wz) / 0.15)
        low = BOTH[self.origin]
        # Recover the rolling-loss term used by V0.2 after scaling the template.
        loss = (
            0.072
            - 0.015 * _smooth(1 - stride * stride)
            - stride * stride * np.mean(low[0, 12:]) / ROLL
        )
        u[12:, 1] += active * self.slow_mix * loss * ROLL
        u[12:, 1] = np.clip(u[12:, 1] - active * self.drift[0] * ROLL, -15.0, 15.0)
        # Convert lateral rate offsets to hip excursion over the stance.
        delta = (1 - self.slow_mix) * sweep(self.phase) / f + self.slow_mix * sweep(
            theta + align(low)
        ) / freq
        u[:4, 0] -= active * self.drift[1] * delta / 0.447
        u[:4, 0] += (
            active
            * self.slow_mix
            * delta
            * FORE
            * (0.3015 / 0.447)
            * (2 * self.integral)
        )

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        # Low speed is an extrapolation, not a fit to the aborted C trials.
        r = abs(wz) / YAW_CAP
        stride = np.sqrt(r)
        w = BOTH[self.origin]
        dev = harmonics(w, self.slow_angle)
        self.slow_angle = (self.slow_angle + DT * f * stride) % 1.0
        self.fast = max(self.fast - YAW_CAP * f * DT, abs(request), abs(wz))
        blend = (
            (1 - _smooth((self.fast - LOW) / (MID - LOW)))
            * self.turn_share
            * _smooth(self.age)
            * handover
        )
        self.slow_mix = min(self.slow_mix + 0.08, blend)
        v = self.slow_mix
        if legs and v:
            q = Q_STAND[:12] + self.blend * stride * (
                w[0, :12] - Q_STAND[:12] + dev[:12]
            )
            q[:4] -= 0.205 * FORE * err
            # Equal length segments: constrain the mean leg angle in swing.
            q[4:8] -= stride * self.blend * (dev[4:8] + 0.5 * dev[8:12])
            u[:12, 0] += v * (q - u[:12, 0])
        if wheels:
            share = split(w)
            fb = 3 * err + (1.8 + 3 * _smooth(1 - r)) * self.integral
            target = (
                r * (w[0, 12:] + dev[12:]) + (vx - SIDE * TRACK * share * fb) * ROLL
            )
            band = (
                (1 - _smooth((self.fast - MID) / MID))
                * self.turn_share
                * _smooth(self.age)
            )
            u[12:, 1] += band * (share - 1) * (-SIDE * TRACK) * ROLL * (wz + fb)
            u[12:, 1] = np.clip(u[12:, 1] + v * (target - u[12:, 1]), -15, 15)
