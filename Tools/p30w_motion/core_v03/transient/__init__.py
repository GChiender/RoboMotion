"""Short-pulse release hypothesis. Offline simulation only."""

import numpy as np

from ..continuous import Controller as Clock
from ..controller import DT, MID, Q_STAND, TURNS, _smooth
from ..settling import Controller as Settling

__version__ = "0.3.6-sim"


def share(cycles):
    """Use the existing half-to-full-cycle gait handover for the brake."""
    return float(_smooth((cycles - 0.5) / 0.5))


class Controller(Settling):
    def reset(self):
        super().reset()
        self.dwell = 0.0
        self.partial = False
        self.fraction = 1.0
        self.short_hits = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        old = self.velocity[2]
        # Use only information available before the first falling edge. The
        # selected weight persists until the previous support is unloaded.
        descending = (
            np.shape(command) == (3,)
            and self.spin_mix == 1.0
            and not self.combined
            and not any(command[:2])
            and not self.armed
            and command[2] * old >= 0
            and (
                abs(command[2]) < abs(old)
                or (self.partial and old == command[2] == 0.0)
            )
        )
        start = (
            not self.partial
            and abs(old) > MID
            and not self.anchor
            and self.scale == 1.0
            and 0.0 < self.dwell < 1.0
        )
        if descending and (start or self.partial):
            # Get the pre-braking targets, including the original calf guard.
            # Interpolate before applying gains, even if the old scale was 0.
            u = Clock.step(self, omega, gravity, q, dq, command, mode)
            if start:
                self.fraction = share(self.dwell)
                self.anchor = abs(old)
                self.partial = True
                self.short_hits += 1
            if not self.blend:
                self.partial = False
                self.fraction = self.scale = 1.0
                self.anchor = 0.0
            else:
                self.scale = 1.0 - self.fraction * (
                    1.0 - abs(self.velocity[2]) / self.anchor
                )
                if self.scale < 1.0:
                    u[:12, 0] = Q_STAND[:12] + self.scale * (u[:12, 0] - Q_STAND[:12])
                    u[12:, 1] *= self.scale
                    self.modified += 1
        else:
            u = super().step(omega, gravity, q, dq, command, mode)
            self.partial = False
            self.fraction = 1.0
        yaw = self.velocity[2]
        if (
            self.spin_mix == 1.0
            and not self.combined
            and abs(yaw) > MID
            and abs(yaw) >= abs(old)
            and yaw * old >= 0.0
        ):
            self.dwell = min(1.0, self.dwell + DT * TURNS[1 if yaw > 0 else -1][0])
        else:
            self.dwell = 0.0
        return u
