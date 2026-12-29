"""MuJoCo-only same-direction restart experiment, independent of yaw planning."""

from core_v03.controller import DT, MID, YAW_CAP, _smooth
from joined import Joined


class Contact(Joined):
    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        # active is the inherited latch for a right-to-right restart. Preserve
        # first-cycle changes in Joined, settled entries, reversals and releases.
        if self.active and not self.rested and self.age > 1.0:
            # FR/RL swing runs from 0.05 to 0.5. Ramp up to its middle
            # and use the same half-swing width to release after touchdown.
            t = self.phase
            gate = _smooth((t - 0.05) / 0.225) * (1 - _smooth((t - 0.5) / 0.225))
            gate *= _smooth((abs(self.velocity[2]) - MID) / (YAW_CAP - MID))
            if not self.ramped:
                # Preserve nearly uninterrupted turns. A ramped restart
                # already blends in through the accepted-rate factor.
                a = self.brake_deficit / YAW_CAP
                gate *= _smooth((a - MID / YAW_CAP) / (1 - MID / YAW_CAP))
            # One backward-Euler impedance step on positive extension only,
            # using the delayed encoder, never the simulator contact force.
            tau = u[10, 4] / u[10, 3]
            dt = DT * tau / (DT + tau)
            u[10, 0] -= gate * dt * max(0.0, dq[10])
        return u
