"""Stand feedback with samples whose acquisition ended at least 5ms ago, in simulation."""

from itertools import product
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from collections import deque
from hashlib import sha256
import numpy as np
import independent, full_imu
from stand_guard import row
from last_window import Gate, Local
from delay_check import CONDITIONS, delayed
from rebound import LIMIT, RIGHT, SLOW
from route_probe import NEIGHBOR
from settle import ROOM
from core_v03.controller import SIDE, TRACK, ROLL
from measure import tl, sim
from review import check, BASE, rows
from guard_review import detail, ident
from joint_guard import data

TECHNIQUES = tuple(f"{key}_{i}" for key in ("cap", "mean") for i in range(1, 5))
TRIALS = (LIMIT, RIGHT, SLOW, NEIGHBOR)


def sequence(t, w, now, visible):
    if (
        len(t) != 5
        or len(w) != 5
        or tuple(t) != tuple(range(now - 25, now, 5))
        or not np.isfinite(w).all()
        or w[-1] != visible
    ):
        raise ValueError("missing, stale or future gyro")
    return tuple(w)


def damped(w, n, cap):
    if len(w) != 5 or not 1 <= n <= 4 or not np.isfinite(w).all():
        raise ValueError("gyro window")
    avg = (w[-1 - n] + w[-1] + 2 * sum(w[-n:-1])) / (2 * n)
    if avg * w[-1] <= 0:
        return 0.0
    if cap and abs(avg) > abs(w[-1]):
        return w[-1]
    return avg


class Observer(sim.Recorder):
    def __init__(self, *args):
        super().__init__(*args)
        self.samples = deque(maxlen=6)
        self.used = []

    def sample(self, m, d):
        super().sample(m, d)
        # Only this IMU measurement goes to the receive buffer.
        if self.count % 10 == 0:
            self.samples.append((self.count // 2, float(d.qvel[5])))

    def tick(self, z, stand=False):
        if stand:
            t, w = zip(*list(self.samples)[:5])
            samples = sequence(t, w, self.count // 2, self.w.gyro[2])
            self.w.controller.recent = samples
            self.used.append(samples)
        return super().tick(z, stand)

    def finish(self):
        return dict(**super().finish(), used=np.array(self.used))


class Window(Local):
    def reset(self):
        super().reset()
        self.recent = None
        self.active_updates = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if mode == "stand" and not any(command) and self.weight:
            check(self.recent is not None and self.recent[-1] == omega[2], "old gyro")
            w = damped(self.recent, self.n, self.cap_mean)
            x = u[12:, 1]
            if w != omega[2] and max(abs(x)) < ROOM - 1.0e-9:
                delta = SIDE * TRACK * ROLL * (w - omega[2]) * 6.0 * self.weight
                if max(abs(x + delta)) <= ROOM:
                    x += delta
                    self.active_updates += 1
        self.recent = None
        return u


def model(name):
    if name not in TECHNIQUES:
        raise ValueError(name)
    mode, h = name.split("_")
    return type("IdleMotor", (Window,), dict(cap_mean=mode == "cap", n=int(h)))


def run(job):
    mode, label, k = job
    with (
        patch.object(full_imu, "Braked", model(mode)),
        patch.object(independent, "World", delayed(independent.World, label)),
        patch.object(sim, "Recorder", Observer),
    ):
        return full_imu.motion(k, tail=500, route=Gate)


def confirm(d):
    start = int(d["off"])
    index = np.arange(start, start + 500) * 40
    expected = d["body"][
        index[:, None] - np.array([50, 40, 30, 20, 10])[None, :] - 1, 5
    ]
    check(
        d["used"].shape == (500, 5)
        and np.array_equal(d["used"], expected)
        and np.array_equal(d["used"][:, -1], d["gyro"][start:, 2]),
        "arrival mismatch",
    )


def result(job, d, p, info):
    confirm(d)
    return dict(
        **row(job, d, p, info), used_sha=sha256(d["used"].tobytes()).hexdigest()
    )


def simulate(job):
    return result(job, *run(job))


def audit(a):
    check(len(a) == len(TECHNIQUES) * len(TRIALS) * len(CONDITIONS), "trial count")
    inputs = detail(data(BASE / "bound_focus"))
    for mode in TECHNIQUES:
        group = detail([r for r in a if r["version"] == mode])
        check(set(group) == set(product(CONDITIONS, TRIALS)), "grid")
        for key, v in group.items():
            check(
                inputs[key]["initial_mit"] == v["initial_mit"]
                and inputs[key]["packet_hash"] == v["packet_hash"],
                "pre-release stream mismatch",
            )
        print(
            mode,
            sum(int(r["extended_failed"]) for r in group.values()),
            *(
                round(max(abs(float(r[f])) for r in group.values()), 5)
                for f in (
                    "error",
                    "late_error",
                    "tail_travel",
                    "late_last_ms",
                    "tail_load",
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    jobs = list(product(TECHNIQUES, CONDITIONS, TRIALS))
    with ProcessPoolExecutor(10) as pool:
        a = list(pool.map(simulate, jobs))
    table = BASE / "idle_fir.csv"
    tl.table(table, a)
    audit(rows(table))
