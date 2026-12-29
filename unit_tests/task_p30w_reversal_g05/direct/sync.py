"""Preserve angular sweep and shift selected diagonal's bend arc by measured actuator timing."""

from direct.probe import run, Hip
from itertools import product
from core_v03.controller import DT, _smooth
from impact.lift import correct_lift


class Sync(Hip):
    def _direct_lift(self, u, omega, q):
        if (
            not self.active
            or not self.in_brake
            or self.ramped
            or self.rested
            or self.age > 1
        ):
            return super()._direct_lift(u, omega, q)
        time, location, damp = self.label.split("_")
        delay = {
            "tau": 0.0,
            "encoder": 0.002,
            "hip": 0.004,
            "sensor": 0.006,
            "hold": 0.01,
            "lag": 0.02,
        }[time]
        b = u.copy()
        b[10, 4] += delay * b[10, 3]
        correct_lift(
            self, b, omega, q, "causal", rate_scale=True, rear_only=location == "rear"
        )
        if location == "diag":
            correct_lift(self, u, omega, q, "rate")
            u[[5, 6, 9, 10], 0] = b[[5, 6, 9, 10], 0]
        else:
            u[4:12, 0] = b[4:12, 0]

    def modify(self, u, omega, q, dq):
        time, location, damp = self.label.split("_")
        if damp == "free":
            return
        t = self.phase
        f = _smooth((t - 0.275) / 0.145) * (1 - _smooth((t - 0.42) / 0.08))
        for i, sgn in [(2, 1.0), (1, -1.0)]:
            v = sgn * max(0.0, sgn * dq[i])
            tau = u[i, 4] / u[i, 3]
            period = DT if damp == "hold" else tau if damp == "kd" else tau * 0.5
            u[i, 0] -= f * period * v


if __name__ == "__main__":
    run(
        Sync,
        [
            "_".join(a)
            for a in product(
                ["tau", "encoder", "hip", "sensor", "hold", "lag"],
                ["rear"],
                ["free", "hold", "half", "kd"],
            )
        ],
    )
