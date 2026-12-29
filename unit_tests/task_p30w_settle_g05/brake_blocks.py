"""Attribute the same-input braking gap to five groups of simulated initial states."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product, permutations
from hashlib import sha256
from math import comb
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from brake_native import (
    rep,
    tl,
    BASE,
    ROOT,
    checked_data,
    filename,
    LABELS,
    MS,
    STEP,
    N,
)
from delay_check import delayed
from review import check, close, rows, load_trace

FIELDS = ("configuration", "linear", "angular", "legs", "wheels")
COLS = "event mu queue origin".split()


def cases():
    return list(
        product(LABELS, [0.5, 0.7, 0.9], ["nominal", "all_4ms"], ["board", "grid"])
    )


def marginal(y):
    check(y.shape == (32,) and np.isfinite(y).all(), "counterfactual coverage")
    effects = []
    for i in range(5):
        flag = 1 << i
        a = [s for s in range(32) if not flag & s]
        d = [y[s | flag] - y[s] for s in a]
        phi = sum(v / (5 * comb(4, s.bit_count())) for v, s in zip(d, a, strict=True))
        effects.append((phi, min(d), max(d)))
    return np.array(effects).T


def permute(y):
    out = np.zeros(5)
    for order in permutations(range(5)):
        before = 0
        for j in order:
            after = before + (1 << j)
            out[j] += y[after] - y[before]
            before = after
    return out / 120


def reframe(v, source, target):
    if source == target:
        return v.copy()
    a = target - source
    c, s = np.cos(a), np.sin(a)
    x, y, z = v
    return np.array([x * c - y * s, x * s + y * c, z])


def source(k, r):
    tag, mu, queue, origin = k
    return load_trace(BASE / "mit_native" / filename((tag, mu, queue, r, origin)))


def swap(worlds, mask):
    choice = [int(bool(mask & (1 << i))) for i in range(5)]
    state = deepcopy(worlds[choice[0]])
    w = worlds[choice[1]]
    state.data.qvel[:3] = reframe(w.data.qvel[:3], rep.yaw(w.data), rep.yaw(state.data))
    state.data.qvel[3:6] = worlds[choice[2]].data.qvel[3:6]
    legs = state.vi[:12]
    state.data.qvel[legs] = worlds[choice[3]].data.qvel[legs]
    wheels = state.vi[12:]
    state.data.qvel[wheels] = worlds[choice[4]].data.qvel[wheels]
    return state


def same(a, b, field):
    check(
        a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(),
        ("unequal paired channel", field),
    )


def rebuild(raw, c, k):
    _, mu, queue, origin = k
    a = SimpleNamespace(t=c.t if origin == "grid" else c.edge)
    worlds = []
    previous = None
    with patch.object(rep, "World", delayed(rep.World, queue)):
        for lag in (0, 200):
            w, u, pre = rep.anchored(raw, a, lag, mu, 100, False)
            ref = source(k, lag)
            same(u, ref["u"], "MIT")
            same(pre, ref["pre_saturated"], "pre")
            same(np.r_[w.data.qpos, w.data.qvel], ref["init"], "initial")
            if previous is not None:
                same(u, previous, "held command")
            worlds.append(w)
            previous = u
    return worlds, u


def one(k):
    raw, events = shared
    c = events[k[0]]
    worlds, u = rebuild(raw, c, k)
    values = []
    for mask in range(32):
        w = swap(worlds, mask)
        init = np.r_[w.data.qpos, w.data.qvel]
        d, _, _ = rep.rollout(w, u, k[1])
        if mask in (0, 31):
            ref = source(k, 200 if mask else 0)
            for f, v in d.items():
                same(v, ref[f], f)
        values.append((init, d["yaw"], d["clips"].sum(), abs(d["pose"][:, 34]).max()))
    d = dict(
        zip(
            ["initial", "yaw", "clips", "body_wz"],
            map(np.asarray, zip(*values, strict=True)),
            strict=True,
        )
    )
    with (dest / filename(k)).open("xb") as f:
        np.savez_compressed(f, **d)
    return int(np.sum(d["clips"]))


def init(data, p):
    global shared, dest
    shared = data
    dest = p


def run(folder, n):
    data = checked_data()
    folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(n, initializer=init, initargs=(data, folder)) as pool:
        counted = list(pool.map(one, cases()))
    print(len(counted), sum(counted), flush=True)


def verify_swaps(q):
    check(q.shape == (32, 45) and np.isfinite(q).all(), "state vectors")
    for i in (0, 31):
        same(q[i], q[i].copy(), "dtype")
    w = rep.World()
    for mask in range(32):
        a, lin, ang, leg, wheel = [q[31 if mask & (1 << j) else 0] for j in range(5)]
        same(q[mask, :23], a[:23], "geometry")
        same(q[mask, 26:29], ang[26:29], "angular")
        same(q[mask, 23 + w.vi[:12]], leg[23 + w.vi[:12]], "leg")
        same(q[mask, 23 + w.vi[12:]], wheel[23 + w.vi[12:]], "wheel")

        def yaw0(v):
            w, x, y, z = v[3:7]
            return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

        close(q[mask, 23:26], reframe(lin[23:26], yaw0(lin), yaw0(a)), "world frame")


def audit(folder=BASE / "mit_blocks"):
    raw, events = checked_data()
    table = []
    terms = []
    for k in cases():
        header = dict(zip(COLS, k, strict=True))
        c = events[k[0]]
        t0 = c.t if k[3] == "grid" else c.edge
        times = raw["imu_board_ns"]
        inside = (times > t0) & (times <= t0 + 600 * MS)
        dt = times[inside] - t0
        y = tl.real.yaw(raw["imu"][inside, 6:10])
        actual = np.degrees(y[-1] - y[0])
        d = load_trace(folder / filename(k))
        verify_swaps(d["initial"])
        check(
            d["yaw"].shape == (32, N + 1)
            and (d["clips"] >= 0).all()
            and np.isfinite(d["yaw"]).all(),
            "angular trajectory",
        )
        for mask in (0, 31):
            h = source(k, 200 if mask else 0)
            same(h["init"], d["initial"][mask], "source state")
            same(h["yaw"], d["yaw"][mask], "source yaw")
            check(np.sum(h["clips"]) == d["clips"][mask], "drive")
        z = rep.short.lookup(d["yaw"].T, dt)
        err = (z[-1] - z[0]) - actual
        for m in range(32):
            table.append(
                dict(
                    **header,
                    source=c.status,
                    mask=m,
                    actual=actual,
                    error=err[m],
                    clips=d["clips"][m],
                    peak_wz=d["body_wz"][m],
                )
            )
        for kind, value in [("signed", err), ("absolute", abs(err))]:
            avg, low, high = marginal(value)
            close(avg, permute(value), "permutation sum")
            close(avg.sum(), value[31] - value[0], "additivity")
            for j, field in enumerate(FIELDS):
                terms.append(
                    dict(
                        **header,
                        source=c.status,
                        quantity=kind,
                        field=field,
                        begin=value[0],
                        end=value[31],
                        shift=value[31] - value[0],
                        contribution=avg[j],
                        minimum=low[j],
                        maximum=high[j],
                        reversal=int(low[j] < 0 < high[j]),
                    )
                )
    group = []
    for tag, kind, j in product(LABELS, ("signed", "absolute"), FIELDS):
        a = [
            r
            for r in terms
            if r["event"] == tag and r["quantity"] == kind and r["field"] == j
        ]
        v = [r["contribution"] for r in a]
        check(len(v) == 12, "repeated or missing cases")
        group.append(
            dict(
                event=tag,
                source=events[tag].status,
                quantity=kind,
                field=j,
                count=len(v),
                mean=np.mean(v),
                minimum=min(v),
                maximum=max(v),
                negative=sum(x < 0 for x in v),
                crossings=sum(r["reversal"] for r in a),
            )
        )
    return dict(
        contexts=len(cases()),
        combinations=len(table),
        terms=len(terms),
        clips=sum(r["clips"] for r in table),
        touched=sum(r["clips"] > 0 for r in table),
        max_wz=max(r["peak_wz"] for r in table),
        strata=group,
    ), dict(block_combinations=table, block_effects=terms, block_summary=group)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        from audit import save

        d, t = audit()
        if len(sys.argv) > 2:
            save(BASE / sys.argv[2], d, t)
        print({k: v for k, v in d.items() if k != "strata"})
    else:
        run(ROOT / sys.argv[1], int(sys.argv[2]))
