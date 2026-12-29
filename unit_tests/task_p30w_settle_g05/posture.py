"""Measured-tilt intervention for high-rate pressure-only simulation. No action interface."""

import sys
import numpy as np
from bilateral import grid
from measure import ROOT
from wheel_margin import Reserved, plans
from core_v03.controller import DT, TURNS, MID, _smooth
from pressure import H, LIVE
from suspension import balance


def entry_rule(omega, g, accepted):
    if not np.isfinite([*omega, *g, accepted]).all() or accepted > 1e-8:
        raise ValueError("invalid right return")
    if abs(accepted) >= LIVE - 1e-8:
        return "running"
    if abs(accepted) < 1e-8:
        if g[0] < 0 and omega[1] < 0 and np.linalg.norm(omega) > 0.06:
            return "pitch"
    elif omega[0] * g[1] < 0:
        return "roll"
    return "existing"


class SupportTurn(Reserved):
    def reset(self):
        super().reset()
        self.recovery = "none"
        self.recovery_steps = 0

    def share(self):
        if self.recovery != "running":
            return 1.0
        cycles = DT * TURNS[-1][0] * self.recovery_steps
        return _smooth(cycles - 1.0)

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if (
            np.shape(command) != (3,)
            or not np.isfinite(command).all()
            or any(command[:2])
        ):
            raise ValueError("pure spin only")
        if mode != "walk" or command[2] >= -MID:
            self.recovery = "none"
            self.recovery_steps = 0
        elif self.gap and self.previous_request < -MID:
            self.recovery = entry_rule(omega, gravity, self.velocity[2])
            self.recovery_steps = 0
            if self.recovery == "roll":
                # Start from a neutral reference only. Never clear sensors,
                # accepted velocity, motor history or the physical state.
                self._clock_reset()
                self._forget()
                self.integral = self.anchor = self.blend = 0.0
                self.scale = 1.0
        u = super().step(omega, gravity, q, dq, command, mode)
        if self.recovery != "none":
            gain = self.share()
            if gain:
                self._guard(u, q, dq)
                if self.recovery != "existing":
                    u[:4, 0] += (
                        0.5 * gain * (-gravity[1] + np.sqrt(H / 9.81) * omega[0])
                    )
                    if self.recovery == "pitch":
                        balance(u, omega, gravity, q, dq, "level", gain)
                    self._guard(u, q, dq)
            self.recovery_steps += 1
        return u

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        if self.recovery != "none" and self.motion_ticks:
            self.drift *= 1.0 - self.share()
        super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)


def run(folder, cls, workers, groups):
    grid.RawTurn = cls
    grid.inputs = plans
    grid.run(folder, groups, workers)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], SupportTurn, int(sys.argv[2]), sys.argv[3:])
