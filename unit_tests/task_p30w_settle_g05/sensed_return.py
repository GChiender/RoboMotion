"""Same-direction pressure diagnostic only. No hardware, deployment or PPO."""

import sys
import numpy as np
from native_return import Native
from angle_control import Fused
from core_v03.controller import MID
from measure import ROOT
from bilateral import grid
from motion_entry import inputs


def outstanding(accepted, wz):
    if not np.isfinite((accepted, wz)).all():
        raise ValueError("invalid motion estimate")
    return abs(accepted) < 1e-8 and wz > 2 * MID


class Sensed(Fused, Native):
    """Rebuild a slow reference on re-entry if the chassis is still turning."""

    def reset(self):
        super().reset()
        self.rebuild = False

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if (
            np.shape(command) != (3,)
            or not np.isfinite(command).all()
            or any(command[:2])
        ):
            raise ValueError("pure spin only")
        z = command[2]
        if mode != "walk" or z <= 0:
            self.rebuild = False
        elif self.gap and z > MID and self.previous_request > MID:
            self.rebuild = outstanding(self.velocity[2], omega[2])
            if self.rebuild:
                # Clear only the stale gait oscillator and its PI reference.
                # Never change commands, accepted velocity or drive state.
                self._clock_reset()
                self._forget()
                self.integral = self.anchor = self.blend = 0.0
                self.scale = 1.0
        return super().step(omega, gravity, q, dq, command, mode)

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if self.rebuild:
            # Use the existing square-root phase progress during acceleration.
            self.restarting = True
            self.surge = 1.0
        return super()._analytic(omega, gravity, q, dq, command, mode)


def run(dest, workers, groups):
    grid.inputs = inputs
    grid.RawTurn = Sensed
    grid.run(dest, groups, workers)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
