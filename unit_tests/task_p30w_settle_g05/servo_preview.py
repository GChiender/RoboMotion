"""One-step inverse damping for the fore/rear hip mode in a local simulator."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
from collections import Counter
import sys
import numpy as np
from core_v03.settling import hip_reference
from hip_preview import DT, change, advance, project_wheels, Braked, yaw_rate
from driver_witness import CONDITIONS, trace, CRITICAL
from measure import tl
import full_imu
from review import BASE, check


def position_change(rate, kp, kd):
    check(
        np.isfinite([kp, kd]).all() and (kp > 0).all() and (kd >= 0).all(),
        "invalid servo",
    )
    return change(rate) * (1.0 + (kd / kp) / DT)


class Servo(Braked):
    wheels = False

    def reset(self):
        super().reset()
        self.previous_rate = None
        self.corrections = 0
        self.max_delta = 0.0
        self.intersected = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        current = np.array([omega[2], yaw_rate(omega, gravity)])
        if self.braking and mode == "walk" and command[2]:
            rate = advance(np.sign(command[2]), self.previous_rate, current, 1)
            if rate:
                old = u[:4, 0].copy()
                u[:4, 0] += position_change(rate, u[:4, 3], u[:4, 4])
                safe = hip_reference(u[:4], q[:4], dq[:4])
                self.intersected += int(not np.array_equal(safe, u[:4, 0]))
                u[:4, 0] = safe
                if self.wheels:
                    u[12:, 1] = project_wheels(u[12:, 1], rate)
                self.corrections += 1
                self.max_delta = max(self.max_delta, float(max(abs(safe - old))))
        self.previous_rate = current
        return u


class Both(Servo):
    wheels = True


OPTIONS = {"hip": Servo, "both": Both, "baseline": Braked}


def run_one(job):
    who, label, k = job
    fixed = dict(feedback=who, label=label)
    try:
        with patch.object(full_imu, "Braked", OPTIONS[who]):
            d, p, info = trace(k, label)
        a = full_imu.evaluate(k, d, p, info)
        return dict(
            **fixed,
            **{
                f: getattr(p.controller, f, 0)
                for f in ("corrections", "max_delta", "intersected")
            },
            **a,
        )
    except (KeyError, ValueError, AssertionError) as exc:
        return dict(
            **fixed,
            **dict(zip("sign mu r n g m".split(), k)),
            failed=1,
            status=repr(exc),
        )


def grid():
    return list(product([-1], [0.9], [-1.3, 1.3], range(176, 179), [1], range(37, 40)))


def batch(folder, items, workers):
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(run_one, items))
    tl.table(folder, sorted(data, key=lambda r: -len(r)))
    for name in sorted(set(r["feedback"] for r in data)):
        a = [r for r in data if r["feedback"] == name]
        print(
            name,
            len(a),
            sum(r["failed"] for r in a),
            *(
                round(max((abs(r[f]) for r in a if f in r), default=0.0), 6)
                for f in "cycle_wz cycle_psi_dot error short_error max_delta intersected".split()
            ),
            flush=True,
        )


if __name__ == "__main__":
    configs = sys.argv[2:]
    batch(
        BASE / ("servo-" + sys.argv[1] + ".csv"),
        product(configs, CONDITIONS, [CRITICAL] if sys.argv[1] == "pilot" else grid()),
        6,
    )
