"""Analytic braking comparison only. CPU simulation, no PPO or device I/O."""

from ..continuous import Controller as Clock
from ..controller import Q_STAND, MID

__version__ = "0.3.2-sim"


class Controller(Clock):
    """Reduce leg excursions and wheel references together during spin-down."""

    def reset(self):
        super().reset()
        self.anchor = 0.0
        self.scale = 1.0
        self.modified = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        old = self.velocity[2]
        u = super().step(omega, gravity, q, dq, command, mode)
        yaw = self.velocity[2]
        if self.spin_mix != 1.0 or self.combined or command[2] * old < 0:
            self.anchor = 0.0
            self.scale = 1.0
        elif abs(yaw) < abs(old) or yaw == old == 0.0:
            if not self.anchor and abs(old) > MID:
                self.anchor = abs(old)
            if self.anchor:
                self.scale = abs(yaw) / self.anchor
        else:
            self.anchor = 0.0
            self.scale = min(1.0, self.scale + 0.08)
        if self.scale < 1.0:
            u[:12, 0] = Q_STAND[:12] + self.scale * (u[:12, 0] - Q_STAND[:12])
            u[12:, 1] *= self.scale
            self.modified += 1
        return u
