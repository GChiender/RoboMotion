"""Log common-mode wheel compensation and measured terminal stance, without changing the plant."""

from unittest.mock import patch
import numpy as np
from heading_total import Braked
from full_imu import evaluate
from driver_witness import trace
from brake_tail import LIMIT
from review import BASE
from measure import tl
from core_v03.controller import Q_STAND, FORE, ROLL, TRACK
import full_imu

TOUCH = (1, 0.9, -1.3, 150, 20, 38)


class Compare(Braked):
    def reset(self):
        super().reset()
        self.history = []

    def _balance(self, u, *args):
        self.entry = u[12:, 1].copy()
        r = super()._balance(u, *args)
        self.exit = u[12:, 1].copy()
        return r

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        self.entry = self.exit = None
        u = super().step(omega, gravity, q, dq, command, mode)
        self.history.append(
            dict(
                mode=mode,
                omega=omega[2],
                hip=FORE @ (q[:4] - Q_STAND[:4]) / 4,
                dhip=FORE @ dq[:4] / 4,
                hip_ref=FORE @ (u[:4, 0] - Q_STAND[:4]) / 4,
                velocity=self.velocity[2],
                mix=self.slow_mix,
                weight=self.weight,
                blend=self.blend,
                drift=self.drift[0],
                **{
                    k + str(n): a[n] if a is not None else ""
                    for k, a in [
                        ("pre", self.entry),
                        ("post", self.exit),
                        ("final", u[12:, 1]),
                        ("wheel", dq[12:]),
                    ]
                    for n in range(4)
                },
            )
        )
        return u


def check_one(k, name):
    with patch.object(full_imu, "Braked", Compare):
        d, p, z = trace(k, "nominal")
        a = evaluate(k, d, p, z)
    h = [
        dict(t=i, remaining=p.off - i, **u)
        for i, u in enumerate(p.controller.history[-len(d["request"]) :])
    ]
    tl.table(BASE / name, h)
    print(k, a["error"], a["wheel"], p.off)
    for r in h:
        if any(abs(r["final" + str(n)]) >= 15 for n in range(4)):
            print(r)


if __name__ == "__main__":
    check_one(TOUCH, "touch-diagnostic.csv")
    check_one(LIMIT, "creep-diagnostic.csv")
