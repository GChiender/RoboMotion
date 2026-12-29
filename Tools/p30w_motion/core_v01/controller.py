"""P30W numeric joint-space controller. CPU only. No transport or policy loaders."""

import numpy as np

LIMBS = ("FL", "FR", "RL", "RR")
NAMES = tuple(
    f"{leg}_{joint}_joint"
    for joint in ("hip", "thigh", "calf", "foot")
    for leg in LIMBS
)
DT = 0.020


def targets(q, wheel):
    mit = np.zeros((16, 6))
    mit[:12, 0] = q[:12]
    mit[12:, 1] = np.clip(wheel, -15.0, 15.0)
    mit[:4, 3:] = (1000.0, 52.0, 110.0)
    mit[4:12, 3:] = (700.0, 17.0, 110.0)
    mit[12:, 3:] = (0.0, 3.0, 60.0)
    return mit


SIDE = np.array([1.0, -1.0, 1.0, -1.0])
FORE = np.array([1.0, 1.0, -1.0, -1.0])
REF = np.array([-0.013418290615, 0.010248577595, 0.038057026863, 0.00169919014])
Q_STAND = np.r_[REF, np.repeat([0.79, -1.49, 0.0], 4)]
TRACK = 0.27979
WHEEL_RADIUS = 0.108
CAP = np.array([1.0, 0.30, 1.30])


def _smooth(v):
    x = np.clip(v, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _posture(fold):
    # Two-stage tuck. Do not pull the wheels underneath before lowering the trunk.
    t = fold * 6.78
    low = _smooth(t / 2.96)
    tuck = _smooth((t - 3.43) / 2.99)
    posture = Q_STAND.copy()
    posture[4:8] += 0.78 * low + 1.52 * tuck
    posture[8:12] -= 1.01 * low
    return posture


class Controller:
    """Analytic rolling and diagonal stepping controller, body frame x forward, y left."""

    names = NAMES

    def __init__(self):
        self.reset()

    def reset(self):
        self.velocity = np.zeros(3)
        self.phase = 0.0
        self.fold = 0.0
        self.integral = 0.0
        self.blend = 0.0
        self.quiet_frames = 0
        self.align = 0
        self.fold_start = None

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        for a, n in ((omega, 3), (gravity, 3), (q, 16), (dq, 16), (command, 3)):
            if np.shape(a) != (n,) or not np.isfinite(a).all():
                raise ValueError("invalid observation or command")
        cmd = np.asarray(command, float)
        if (
            mode not in ("walk", "stand", "sit")
            or abs(np.linalg.norm(gravity) - 1.0) > 0.001
            or gravity[2] > -0.65
            or (mode != "walk" and np.any(cmd))
            or np.any(np.abs(cmd) > CAP + 1e-7)
        ):
            raise ValueError("invalid mode or request")
        if self.fold > 0 and np.any(cmd):
            raise ValueError("stand before moving")
        slew = DT * np.array([0.85, 0.48, 5.0])
        self.velocity += np.clip(cmd - self.velocity, -slew, slew)
        vx, vy, yaw = self.velocity
        # Simulated tuck starts only after 200 ms of fresh quiet observations.
        quiet = (
            not np.any(self.velocity)
            and self.blend == 0.0
            and np.linalg.norm(omega) < 0.08
            and np.max(np.abs(dq)) < 0.15
            and gravity[2] < -0.98
        )
        self.quiet_frames = self.quiet_frames + 1 if quiet else 0
        # A1 timing rounded to 20 ms. Move through the same geometric
        # path in reverse after the initial 2.22 s hip alignment.
        if mode == "sit":
            self.align = 0
            self.fold_start = None
            if (self.fold > 0.0 or self.quiet_frames >= 10) and abs(omega[2]) < 0.18:
                self.fold = min(1.0, round(self.fold * 339 + 1) / 339)
        elif self.fold == 1.0 and self.align < 111:
            if self.fold_start is None:
                self.fold_start = np.asarray(q)[:12].copy()
            self.align += 1
            u = _smooth(self.align / 111)
            return targets((1.0 - u) * self.fold_start + u * _posture(1.0)[:12], 0.0)
        elif self.fold > 0:
            self.fold = max(0.0, round(self.fold * 339 - 1) / 339)
        if self.fold > 0:
            return targets(_posture(self.fold), 0.0)
        strength = min(1.0, max(abs(vy) / 0.01, abs(yaw) / 0.15))
        self.blend += float(np.clip(strength - self.blend, -0.08, 0.08))
        error = yaw - omega[2]
        if self.blend:
            self.integral = np.clip(self.integral + error * DT, -0.55, 0.55)
        else:
            self.integral = 0.0
        rate = yaw + 0.4 * error + self.integral * 1.8
        # Simulation-only compensation for rolling loss during support transfer.
        # Kept separate from the requested base vx and measured in the evaluation.
        wheel = (vx + 0.067 * self.blend - SIDE * TRACK * rate) * (4 / 3) / WHEEL_RADIUS
        target = Q_STAND.copy()
        if self.blend:
            # Opposing diagonals exchange support. The wheel axle moves
            # opposite the local lateral velocity during ground contact.
            freq = 1.9
            self.phase = (self.phase + DT * freq) % 1.0
            ph = (self.phase + np.array([0.0, 0.5, 0.5, 0.0])) % 1.0
            stance = 0.55
            u = np.maximum(0.0, (ph - stance) / (1 - stance))
            lift = 0.064 * np.sin(np.pi * u) ** 2 * self.blend
            ph = (ph + 0.08) % 1.0
            u = np.maximum(0.0, (ph - stance) / (1 - stance))
            sweep = np.where(
                ph < stance, 0.5 * stance - ph, stance * (_smooth(u) - 0.5)
            )
            hip = (
                sweep
                * (vy - 0.07 * yaw + FORE * 0.3015 * (yaw + 2.0 * self.integral))
                / (0.447 * freq)
            )
            target[:4] += np.clip(hip, -0.50, 0.50)
            hip = np.asarray(q)[:4] - REF
            height = (
                0.64 * np.cos(0.79) - lift + SIDE * 0.21279 * np.sin(hip)
            ) / np.cos(hip)
            bend = np.arccos(np.clip(height / 0.64, 0.25, 0.94))
            target[4:8] += bend - 0.79
            target[8:12] -= 2 * (bend - 0.79)
        else:
            self.phase = 0.0
        return targets(target, wheel)
