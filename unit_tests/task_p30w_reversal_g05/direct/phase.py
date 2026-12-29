from direct.probe import run, Hip
from itertools import product
from core_v03.controller import DT, _smooth
from core_v01.controller import REF, SIDE
import numpy as np


class Phase(Hip):
    def modify(self, u, omega, q, dq):
        location, horizon, mode, offset = self.label.split("_")
        t = self.phase
        if t > 0.55:
            return
        f = _smooth((t - 0.275) / 0.145) * (1 - _smooth((t - 0.42) / 0.08))
        if horizon == "swing":
            f = _smooth((t - 0.05) / 0.225) * (1 - _smooth((t - 0.42) / 0.08))
        for i, sgn in [(2, 1.0)] if location == "rl" else [(2, 1.0), (1, -1.0)]:
            ref, kp, kd = u[i, 0], u[i, 3], u[i, 4]
            tau = kd / kp
            if mode == "imbalance":
                err = sgn * max(0.0, sgn * (ref - q[i])) * DT / (DT + tau)
            elif mode == "centroid":
                err = sgn * max(0.0, sgn * dq[i]) * DT * 0.5
            elif mode == "slip":
                err = sgn * max(0.0, sgn * dq[i] + 0.3015 / 0.447 * abs(omega[2])) * DT
            elif mode == "brake":
                err = sgn * max(0.0, sgn * dq[i]) * tau
            shift = f * err
            u[i, 0] -= shift
            if offset == "ik":
                # Use geometry to preserve vertical position to first order.
                alpha = q[i] - REF[i]
                j = -0.32 * np.cos(alpha) * np.sin(q[i + 4] + q[i + 8])
                if j > 0:
                    delta = -shift * SIDE[i] * 0.21279 / j
                    u[i + 8, 0] += delta
                    u[i + 4, 0] -= delta * 0.5


if __name__ == "__main__":
    run(
        Phase,
        [
            "_".join(a)
            for a in product(
                ["rl", "diag"],
                ["swing", "late"],
                ["imbalance", "slip", "brake"],
                ["none", "ik"],
            )
        ],
    )
