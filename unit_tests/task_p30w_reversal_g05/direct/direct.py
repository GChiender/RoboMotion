"""Only soften positive outward abduction during the first diagonal's late swing."""

from brake_contact import BrakeContact
from core_v03.controller import _smooth, YAW_CAP


class Direct(BrakeContact):
    def reset(self):
        super().reset()
        self.brake_deficit = 0.0

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if self.edge:
            self.brake_deficit = YAW_CAP - abs(self.velocity[2])
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if not (
            self.active
            and self.in_brake
            and not self.ramped
            and not self.rested
            and self.age <= 1
        ):
            return u
        # The FR/RL pair's lift peak is at 0.275 and its sweep uses +0.08
        # phase lead. End at its current nominal touchdown phase of 0.5.
        t = self.phase
        weight = _smooth((t - 0.275) / 0.145) * (1.0 - _smooth((t - 0.42) / 0.08))
        # Exclude near-uninterrupted spin, then engage over half an
        # impedance time at the existing yaw acceleration limit.
        duration = u[2, 4] / u[2, 3]
        weight *= _smooth((self.brake_deficit - 5 * duration) / (2.5 * duration))
        for i, outward in ((2, 1.0), (1, -1.0)):
            # A position offset -(kd/kp)*dq counters outward motion only,
            # before the same joint guards, with unchanged MIT gains.
            v = outward * max(0.0, outward * dq[i])
            u[i, 0] -= weight * (u[i, 4] / u[i, 3]) * v
        return u
