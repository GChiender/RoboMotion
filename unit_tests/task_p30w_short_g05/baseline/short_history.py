"""Reproduce two historical forecast scans with read-only 0.5 ms telemetry.

All pre-start controller values are sampled before the second yaw request.
The solver and protection checks remain those of scan_join.finish.
"""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from fixed_cases import HERE as OLD, ZERO, rows, schedule, warm, tl
from scan_join import finish, plan
from torque.substeps import DriveTap, summary, MS, PERIOD, WINDOW

SOURCES = {
    "short": "1a2d4a48f01c092d6843d77f6df6cd1b9f5282e5d012c301be1687893bfef91e",
    "smooth_short": "c89205f66b2d8ecb0ce99c5a0b5ceb860dc8d52584bfaed8d214cacf11c8aeab",
}


def key(r):
    return (
        r["shape"],
        float(r["mu"]),
        float(r["w"]),
        *(int(r[k]) for k in ("n", "pause", "sign", "m")),
    )


def sources():
    result = []
    for mode, digest in SOURCES.items():
        path = OLD / "forecast" / (mode + ".csv")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(path)
        data = rows(path)
        if sorted(map(key, data)) != plan(mode):
            raise ValueError("input cases changed")
        result.extend(data)
    return result


def compare(expected, actual):
    for name, ref in expected.items():
        value = actual[name]
        if ("" if value is None else str(value)) != ref:
            raise AssertionError((key(expected), name, ref, value))


def verify(data):
    source = sources()
    if sorted(map(key, source)) != sorted(map(key, data)):
        raise AssertionError("missing or duplicated case")
    reference = {key(r): r for r in source}
    for r in data:
        compare(reference[key(r)], r)
        if int(r["prior_clips"]) or int(r["clips"]) != int(r["drive_clips"]):
            raise AssertionError("clip accounting changed")
    for shape, expected in (
        ("step", list(range(6, 14))),
        ("smooth", [4, 6, *range(10, 17)]),
    ):
        failed = [r for r in data if r["shape"] == shape and r["outcome"] != "complete"]
        if sorted(int(r["pause"]) for r in failed) != expected:
            raise AssertionError("unexpected failed pauses")
        if not all(
            float(r["w"]) == -1.3
            and int(r["sign"]) == 1
            and r["outcome"] == "attitude_reject"
            for r in failed
        ):
            raise AssertionError("unexpected failure type")


class Observer:
    """Delegate all physics and controller steps, recording each completed tick."""

    def __init__(self, world):
        self.world = world
        self.events = []

    def __getattr__(self, k):
        return getattr(self.world, k)

    def step(self, u, mode):
        sat = self.world.saturation.copy()
        out = self.world.step(u, mode)
        c = self.world.controller
        self.events.append(
            (
                u[2],
                self.world.saturation - sat,
                int(c.restarting),
                c.scale,
                c.velocity[2],
                c.offset,
                c.angle,
                c.lag,
            )
        )
        return out


def observe(w, after, stand):
    ctl = w.controller
    state = dict(
        velocity_wz=ctl.velocity[2],
        gyro_wz=w.gyro[2],
        blend=ctl.blend,
        origin=ctl.origin,
        direction=ctl.direction,
        angle=ctl.angle,
        elapsed=ctl.elapsed,
        age=ctl.age,
        integral=ctl.integral,
        drift_x=ctl.drift[0],
        drift_y=ctl.drift[1],
        quiet_frames=ctl.quiet_frames,
        brake_scale=ctl.scale,
        brake_anchor=ctl.anchor,
        high_rate=int(ctl.high_rate),
        guard=int(ctl.guarding),
    )
    proxy = Observer(w)
    tap = DriveTap(w, len(after))
    w.contact_callback = tap
    try:
        metrics = finish(proxy, after, stand)
    finally:
        w.contact_callback = tap.previous
    command, sat, restart, scale, velocity, _, _, lag = map(
        np.asarray, zip(*proxy.events, strict=True)
    )
    np.testing.assert_array_equal(command, after[: len(command)])
    raw = tap.finish(dict(cmd=command, clips=sat))
    drive = summary(raw, 0, len(raw["margin"]))
    drive["drive_clips"] = drive.pop("clips")
    f = raw["normal"][: WINDOW * PERIOD, 2]
    n = np.flatnonzero(scale == 1.0)
    return dict(
        **metrics,
        **state,
        **drive,
        restart_first=int(restart[0]),
        velocity_first=velocity[0],
        scale_first=scale[0],
        scale_full_ms=20 * int(n[0]) if len(n) else None,
        lag480=lag[WINDOW - 1],
        rl_peak480_n=f.max(),
        rl_peak480_ms=MS * f.argmax(),
        rl_peak20mean480_n=np.convolve(f, np.ones(PERIOD) / PERIOD, mode="valid").max(),
        rl_impulse480_ns=f.sum() * MS / 1000,
        rl_peak_full_n=raw["normal"][:, 2].max(),
    )


def batch(items):
    shape, mu, rate, n, _, _, m = key(items[0])
    start, _, _ = schedule(shape, rate, n, 0, 1, m)
    primary = warm("forecast", mu, start)
    now = 0
    result = []
    for r in sorted(items, key=key):
        kind, ground, w, first, gap, sign, second = key(r)
        tl.need((kind, ground, w, first) == (shape, mu, rate, n), "invalid prefix")
        before, after, stand = schedule(shape, rate, n, gap, sign, second)
        np.testing.assert_array_equal(before, np.r_[start, np.zeros(gap)])
        while now < gap:
            primary.step(ZERO)
            now += 1
        row = dict(
            branch="forecast",
            shape=shape,
            mu=mu,
            w=rate,
            n=n,
            pause=gap,
            sign=sign,
            m=second,
            **observe(deepcopy(primary), after, stand),
        )
        compare(r, row)
        result.append(row)
    return result


def run(path):
    if path.exists():
        raise FileExistsError(path)
    groups = defaultdict(list)
    for r in sources():
        groups[key(r)[:4]].append(r)
    jobs = [g[i : i + 8] for g in groups.values() for i in range(0, len(g), 8)]
    with ProcessPoolExecutor(max_workers=7) as workers:
        data = [r for output in workers.map(batch, jobs) for r in output]
    verify(data)
    tl.table(path, data)
    verify(rows(path))
    print(
        "Matched 136 forecast rows, including 8 step and 9 smooth attitude rejections."
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
