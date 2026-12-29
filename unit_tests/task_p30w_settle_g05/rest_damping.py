"""Compare energy dissipation in the final stand. No feedback from simulated ground truth."""

from itertools import product
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from hashlib import sha256
from pathlib import Path
import numpy as np
from core_v03.controller import DT, TRACK, ROLL, SIDE, FORE
from core_v03.settling import hip_reference
from settle import ROOM
from review import BASE, check, load_trace
from driver_witness import trace, CONDITIONS, rates
from brake_tail import LIMIT
from full_imu import evaluate, Braked, tl
import full_imu

RIGHT = (1, 0.9, -1.3, 163, 20, 15)
MODES = ("baseline", "step", "damper", "matched", "remove")


def agree(a, b):
    return (a + b) * 0.5 if a * b > 0 else 0.0


def hip_damping(rate, tau):
    return FORE * (rate * 0.3015 / 0.447 * tau)


class StandControl:
    rule = "baseline"

    def reset(self):
        super().reset()
        self.gyro_prev = None
        self.count_limit = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if mode == "stand" and not any(command) and self.weight:
            if self.rule in ("step", "damper"):
                tau = DT if self.rule == "step" else float(np.mean(u[:4, 4] / u[:4, 3]))
                u[:4, 0] += hip_damping(omega[2], tau)
                safe = hip_reference(u[:4], q[:4], dq[:4])
                self.count_limit += int(not np.array_equal(safe, u[:4, 0]))
                u[:4, 0] = safe
            if self.rule in ("matched", "remove"):
                if max(abs(u[12:, 1])) < ROOM - 1.0e-9:
                    gyro = (
                        agree(self.gyro_prev, omega[2])
                        if self.gyro_prev is not None and self.rule == "matched"
                        else 0.0
                    )
                    delta = SIDE * TRACK * ROLL * (gyro - omega[2]) * 6.0 * self.weight
                    if np.max(abs(u[12:, 1] + delta)) <= ROOM:
                        u[12:, 1] += delta
        self.gyro_prev = omega[2]
        return u


def type_for(cls, option):
    class Device(StandControl, cls):
        rule = option

    return Device


def study(job):
    opt, k, label = job
    with patch.object(full_imu, "Braked", type_for(Braked, opt)):
        d, p, info = trace(k, label)
    v = evaluate(k, d, p, info)
    path = (
        BASE / ("brake-tail" if k == LIMIT else "brake-tail-right") / (label + ".npz")
    )
    original = load_trace(path)
    start = p.off
    for n in ("mit", "accepted", "request", "pos", "yaw"):
        check(d[n][:start].tobytes() == original[n][:start].tobytes(), "changed prefix")
    for n in ("body", "normal"):
        check(
            d[n][: start * 40].tobytes() == original[n][: start * 40].tobytes(),
            "changed substeps",
        )
    psi = rates(d)[start * 40 :]
    y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0])) - v["target_deg"]
    return dict(
        rule=opt,
        label=label,
        guard=p.controller.count_limit,
        at_zero=y[start],
        first_500=y[start + 25],
        peak_tail=max(abs(y[start:])),
        tail_peak_w=max(abs(psi)),
        last_500_w=max(abs(psi[-1000:])),
        travel_after=sum(abs(np.diff(y[start:]))),
        **v,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(18) as pool:
        a = list(pool.map(study, product(MODES, [LIMIT, RIGHT], CONDITIONS)))
    tl.table(BASE / "rest-damping.csv", a)
    for name in MODES:
        g = [r for r in a if r["rule"] == name]
        print(
            name,
            len(g),
            sum(r["failed"] for r in g),
            *(
                round(max(abs(r[key]) for r in g), 5)
                for key in (
                    "error",
                    "short_error",
                    "tail_peak_w",
                    "last_500_w",
                    "travel_after",
                    "max_xy",
                    "guard",
                )
            ),
        )
