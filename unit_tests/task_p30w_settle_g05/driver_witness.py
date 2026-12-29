"""Trace the first off-nominal rate failure and its matched queue cases."""

from unittest.mock import patch
import numpy as np
import independent
from full_imu import motion, evaluate
from review import BASE, rows
from delay_check import CONDITIONS, delayed
from heading_repeat import verify_row, identity
from measure import tl

CRITICAL = (-1, 0.9, 1.3, 177, 1, 38)


def trace(k, label, route=None):
    with patch.object(independent, "World", delayed(independent.World, label)):
        return motion(k, **({"route": route} if route else {}))


def rates(d):
    u = d["body"]
    w, x, y, z = u[:, 6:].T
    ny, nz = 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return (ny * u[:, 4] + nz * u[:, 5]) / (ny * ny + nz * nz)


def compare(folder):
    folder.mkdir(exist_ok=False)
    a = [
        r
        for r in rows(BASE / "results/heading_episodes.csv")
        if identity(r) == CRITICAL
    ][0]
    more = [
        u
        for f in sorted((BASE / "heading_drivers").glob("focus_*.csv"))
        for u in rows(f)
        if identity(u) == CRITICAL
    ]
    ref = {r["label"]: r for r in more}
    ref["nominal"] = a
    rec = []
    for tag in CONDITIONS:
        d, p, z = trace(CRITICAL, tag)
        v = evaluate(CRITICAL, d, p, z)
        verify_row(
            {
                k: x
                for k, x in ref[tag].items()
                if k not in ("scope", "label", "clearance_m", "hit")
            },
            v,
        )
        q = rates(d)
        i = abs(q).argmax()
        j = i // 40
        print(
            tag,
            p.waypoint,
            p.start,
            p.off,
            round((i + 1) / 40, 3),
            round(q[i], 5),
            float(d["accepted"][j]),
            flush=True,
        )
        with (folder / (tag + ".npz")).open("xb") as f:
            np.savez_compressed(f, **d)
        for at in range(len(d["request"])):
            sl = slice(at * 40, (at + 1) * 40)
            m = at * 40 + abs(q[sl]).argmax()
            rec.append(
                dict(
                    label=tag,
                    tick=at,
                    since_restart_ms=20 * (at - p.start),
                    before_release_ms=20 * (p.off - at),
                    request=d["request"][at],
                    reference=d["reference"][at],
                    accepted=d["accepted"][at],
                    gyro=d["gyro"][at, 2],
                    end=q[sl][-1],
                    peak=q[m],
                    **{
                        name: d["normal"][m, n]
                        for n, name in enumerate("FL FR RL RR".split())
                    },
                )
            )
    tl.table(folder / "steps.csv", rec)


if __name__ == "__main__":
    compare(BASE / "critical_driver")
