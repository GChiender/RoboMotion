"""Simulation only. Pre-integrate four 200 Hz IMU heading rates for each 50 Hz decision."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import product
from functools import partial
from unittest.mock import patch
import sys
import numpy as np
import from_stand as original
from from_stand import Stand, ROOT, BASE, CONDITIONS, sim, tl, sweep, check, close, rows
from reverse import yaw_rate, DELAY
from review import load_trace


def valid(r, g):
    return (
        np.shape(r) == np.shape(g) == (3,)
        and np.isfinite([r, g]).all()
        and g[2] <= -0.65
        and abs(np.linalg.norm(g) - 1.0) <= 0.001
    )


class Increment:
    """Ticks are 0.5 ms from the start of this turn. Never return the current IMU sample."""

    def __init__(self, omega, g):
        check(valid(omega, g), "invalid origin")
        self.prev = yaw_rate(omega, g)
        self.expected = 0
        self.fault = False
        self.batch = []

    def add(self, t, omega, g):
        check(not self.fault, "invalidated")
        self.fault = True
        check(
            type(t) is int
            and t == self.expected
            and len(self.batch) < 4
            and valid(omega, g),
            "bad IMU stream",
        )
        self.batch.append(np.r_[omega, g])
        self.expected += 10
        self.fault = False

    def read(self, i, omega, g):
        check(not self.fault, "invalidated")
        self.fault = True
        check(
            type(i) is int
            and self.expected == 40 * i
            and len(self.batch) == 4
            and valid(omega, g),
            "missing sample",
        )
        check(np.array_equal(self.batch[-1], np.r_[omega, g]), "inconsistent age")
        rates = [yaw_rate(v[:3], v[3:]) for v in self.batch]
        delta = 0.005 * (0.5 * self.prev + sum(rates[:-1]) + 0.5 * rates[-1]) - 0.01 * (
            self.prev + rates[-1]
        )
        self.prev = rates[-1]
        self.batch.clear()
        self.fault = False
        return float(delta)


class TestStand(Stand):
    __test__ = False

    def __init__(self, *a):
        super().__init__(*a)
        self.integrator = None

    def next(self, tick, omega, down, cancel=False):
        if self.status == "running" and tick == self.ticks and not cancel:
            try:
                if tick == 0:
                    self.integrator = Increment(omega, down)
                else:
                    # Parent still integrates the previous 20 ms trapezoid and 5 ms endpoint term.
                    self.angle += self.integrator.read(tick, omega, down)
            except ValueError:
                self.status = "invalid"
                return 0.0
        return super().next(tick, omega, down, cancel)


def from_body(d):
    """Offline reconstruction for checks only. Pose is never supplied to the angle planner."""
    a, b, c, e = d[:, 6:].T
    down = -np.stack(
        [2 * (b * e - a * c), 2 * (c * e + a * b), 1 - 2 * (b * b + c * c)], axis=1
    )
    return np.column_stack([d[:, 3:6], down])


def paired(d, off):
    base = np.c_[d["gyro"], d["down"]]
    actual = from_body(d["body"][9 : 40 * off : 10])
    close(base[1 : off + 1], actual[2::4], "IMU age")
    start = base[0]
    batch = np.vstack(
        [
            start,
            np.r_[d["boundary"][:3], d["boundary"][3:]] if "boundary" in d else start,
            actual[:-1],
        ]
    )
    check(batch.shape == (1 + 4 * off, 6), "wrong IMU packet count")
    if "packet" in d:
        close(batch[1:], d["packet"], "invalid raw samples")
    # For legacy 50 Hz records there is no sample at 0. Use the strictly
    # earlier -5 ms sample once at t=0. A new run explicitly records both.
    r = -(batch[:, 1] * batch[:, 4] + batch[:, 2] * batch[:, 5]) / (
        batch[:, 4] ** 2 + batch[:, 5] ** 2
    )
    values = []
    for step in (4, 1):
        v = r[::step]
        values.append(
            np.degrees(
                0.005 * step * ((v[0] + v[-1]) * 0.5 + sum(v[1:-1]))
                + DELAY * (v[-1] - v[0])
            )
        )
    return values


MOVEMENT = original.movement


def measure(w, target, tail, cls=TestStand):
    plan = cls(target, w.controller)
    history = []

    class SensorRecorder(sim.Recorder):
        def take(self):
            q = self.w.tick - self.origin
            omega, down = self.w.data.qvel[3:6].copy(), self.w.gravity()
            plan.integrator.add(q, omega, down)
            history.append(np.r_[omega, down])

        def tick(self, z, stand=False):
            if not stand:
                self.take()
            return super().tick(z, stand)

        def sample(self, m, d):
            super().sample(m, d)
            if plan.status == "running" and (self.w.tick - self.origin) % 40 in (
                10,
                20,
                30,
            ):
                self.take()

        def finish(self):
            d = super().finish()
            check(len(history) == 4 * plan.ticks, "missing packets")
            d.update(packet=np.array(history), boundary=history[0])
            return d

    with (
        patch.object(original, "Stand", lambda target, c: plan),
        patch.object(sim, "Recorder", SensorRecorder),
    ):
        r, d = MOVEMENT(w, target, tail)
    sparse, full = paired(d, plan.ticks)
    close(full, r["imu_deg"], "incorrect integral")
    r.update(sparse_bias=sparse - r["at_zero"])
    return r, d


def one(job, cls=TestStand):
    with patch.object(original, "movement", partial(measure, cls=cls)):
        return original.one(job)


def extra():
    return [
        (mu, sign * deg)
        for mu, sign, deg in product(
            [0.57, 0.73, 0.86], [-1, 1], [12, 22.5, 45, 75, 135, 270, 540, 720, 1080]
        )
    ]


def run(folder, n, labels, cls=TestStand):
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(n) as pool:
        for item in labels:
            cases = extra() if item == "extra" else sweep()
            label = "nominal" if item == "extra" else item
            jobs = [(folder, label, mu, target, False) for mu, target in cases]
            if item == "nominal":
                jobs.extend(
                    (folder, label, mu, target, True)
                    for mu, target in cases
                    if abs(target) == 1080
                )
            data = [r for group in pool.map(partial(one, cls=cls), jobs) for r in group]
            tl.table(folder / (item + ".csv"), sorted(data, key=lambda r: -len(r)))
            print(item, len(data), Counter(r["result"] for r in data), flush=True)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:] or CONDITIONS)
