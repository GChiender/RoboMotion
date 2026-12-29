"""R3 add the pre-braking calf guard on the cleared clock, and measure contact."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import csv
import sys
import numpy as np
from core_v03 import settling
from core_v03.controller import TURNS, DT
import restart_map as r
import timeline as tl
import contact_diag as cd


class Guard(settling.Controller):
    compare = False

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        # Re-enable the existing projection at its usual position before braking.
        # This restricted experiment is a constant, high-speed second pulse.
        if (
            self.compare
            and self.high_rate
            and self.origin
            and self.age + DT * TURNS[self.origin][0] > 1.0
        ):
            self.guarding = True
        return super().step(omega, gravity, q, dq, command, mode)


class Trace:
    def __init__(self, w):
        self.w = w
        self.velocity = w.data.qvel.copy()
        self.at = w.tick + 150 * 40
        self.active = None
        self.spans = []
        self.forces = []
        self.guard = []

    def __call__(self, m, d):
        k = self.w.tick - self.at
        if k % 40 == 0:
            self.guard.append(self.w.controller.guarding)
        if -1200 < k <= 1200:
            self.active.add(m, d, self.velocity)
            if k % 400 == 0:
                diag, rows, _ = self.active.finish(self.w)
                self.spans.append(dict(begin_ms=(k - 400) // 2, **diag))
                self.forces.extend(dict(begin_ms=(k - 400) // 2, **z) for z in rows)
        if k in range(-1200, 1200, 400):
            self.active = cd.Interval(self.w, 0.7)
        self.velocity[:] = d.qvel


def job(task):
    w, sign, n = task
    world = r.warm(Guard)
    for ctrl in [w] * n + [0.0] * 74:
        world.step((0.0, 0.0, ctrl))
    rows = []
    spans = []
    forces = []
    for pause in (74, 75):
        if pause == 75:
            world.step(r.ZERO)
        enable = None
        for key in ("keep", "forget", "guard"):
            branch = r.fork(world, "keep" if key == "keep" else "forget")
            branch.controller.compare = key == "guard"
            trace = Trace(branch)
            watch = pause == 74 and key != "guard"
            if watch:
                branch.contact_callback = trace
            else:

                def record(m, d):
                    if branch.tick % 40 == 0:
                        trace.guard.append(branch.controller.guarding)

                branch.contact_callback = record
            row, _ = r.finish(branch, [w * sign] * 150 + [0.0] * 75, 150, True)
            header = dict(w=w, sign=sign, n=n, pause=pause, branch=key)
            if key == "keep":
                enable = trace.guard
                tl.need(any(enable), "no reference projection")
            elif key == "guard":
                np.testing.assert_array_equal(trace.guard, enable)
            else:
                tl.need(not any(trace.guard), "unexpected guard")
            rows.append(dict(**header, **row))
            if watch:
                tl.need(
                    len(trace.spans) == 6
                    and all(z["ticks"] == 400 for z in trace.spans),
                    "missing moment span",
                )
                spans.extend(dict(**header, **z) for z in trace.spans)
                forces.extend(dict(**header, **z) for z in trace.forces)
    return rows, spans, forces


def run(out, workers):
    keys = list(product((-1.3, 1.3), (-1, 1), range(151, 174)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        collected = list(pool.map(job, keys))
    rows, spans, forces = (
        [z for grp in blocks for z in grp] for blocks in zip(*collected, strict=True)
    )
    with (out.parent / "同状态重启.csv").open(encoding="utf-8-sig") as f:
        prev = {
            (float(x["w"]), int(x["sign"]), int(x["n"]), x["branch"]): float(
                x["final_deg"]
            )
            for x in csv.DictReader(f)
        }
    for x in rows:
        if x["branch"] == "guard":
            continue
        ref = prev[(x["w"], x["sign"], x["n"], x["branch"] + str(x["pause"]))]
        tl.need(abs(x["final_deg"] - ref) < 1e-10, "reference changed")
    diffs = []
    for n0 in range(0, len(rows), 3):
        k, f, g = rows[n0 : n0 + 3]
        diffs.append(
            dict(
                w=k["w"],
                sign=k["sign"],
                n=k["n"],
                pause=k["pause"],
                from_guard_deg=g["final_deg"] - f["final_deg"],
                from_clock_deg=g["final_deg"] - k["final_deg"],
                from_both_deg=f["final_deg"] - k["final_deg"],
                projection_new=g["calf_adjustments"],
                projection_keep=k["calf_adjustments"],
            )
        )
    obj = {
        key: r.describe([z[key] for z in diffs])
        for key in ["from_guard_deg", "from_clock_deg", "from_both_deg"]
    }
    obj.update(
        branches=len(rows),
        clips=sum(x["clips"] for x in rows),
        limits=sum(x["wheel_limit"] for x in rows),
        stop_failure=sum(1 - x["stop_ok"] for x in rows),
        matches=2 * len(diffs),
        intervals=len(spans),
        max_momentum_residual=max(abs(x["dL_residual_Nms"]) for x in spans),
    )
    tl.table(out / "小腿保护.csv", rows)
    tl.table(out / "保护差分.csv", diffs)
    tl.table(out / "重启动量.csv", spans)
    tl.table(out / "重启接触.csv", forces)
    tl.dump(out / "r3.json", obj)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
