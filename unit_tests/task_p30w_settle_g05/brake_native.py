"""Reapply only archived MIT in local MuJoCo. No policy, device transport or fit."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from hashlib import sha256
from types import SimpleNamespace
import sys
import numpy as np
from review import BASE, ROOT, rows, check, close, load_trace
from measure import tl
from delay_check import CONDITIONS, delays
import input_replay as rep

MS = tl.MS
STEP = rep.TICK
N = rep.N
ORIGINS = ("board", "grid")
TAG = "event mu queue preroll_ms origin"
OLD = tl.ROOT / "result/contact"
LABELS = tl.LABELS


def jobs():
    return list(product(LABELS, [0.5, 0.7, 0.9], CONDITIONS, [0, 200], ORIGINS))


def windows(t):
    for a, b in ((0, 20), (20, 100), (100, 200), (200, 600), (0, 600)):
        yield a, b, (t > a * MS) & (t <= b * MS)


def velocity_and_position(v):
    return np.c_[v[:, :12], v[:, 28:32]]


def past_indices(t, start, n, delay_ms):
    check(
        t.dtype == np.int64 and t.ndim == 1 and len(t) > 1 and (np.diff(t) > 0).all(),
        "order",
    )
    check(
        delay_ms.shape == (16,)
        and np.isfinite(delay_ms).all()
        and (delay_ms >= 0).all(),
        "bad actuator delay",
    )
    delay = delay_ms * MS
    check(np.array_equal(delay, delay.astype(np.int64)), "fractional nanosecond")
    ts = (
        start
        + np.arange(n, dtype=np.int64)[:, None] * STEP
        - delay.astype(np.int64)[None]
    )
    i = np.searchsorted(t, ts, side="right") - 1
    check(
        (i >= 0).all() and np.max(ts - t[i]) <= 4 * MS and (ts >= t[i]).all(),
        "missing recent MIT",
    )
    return i


def checked_data():
    raw, seq = tl.load()
    check(
        list(raw["joint_names"]) == list(tl.NAMES)
        and tuple(a.tag for a in seq) == LABELS,
        "axis or trial order",
    )
    check(
        list(raw["state_fields"][:2]) == ["position", "velocity"]
        and list(raw["imu_fields"][3:]) == ["wx", "wy", "wz", "qx", "qy", "qz", "qw"],
        "field order",
    )
    for c in seq:
        q = raw["cmd_board_ns"].searchsorted(c.edge)
        check(
            0 <= c.t - c.edge < tl.DT
            and q > 0
            and raw["cmd_board_ns"][q] == c.edge
            and not raw["cmd"][q, :3].any()
            and raw["cmd"][q - 1, 2] != 0,
            "zero edge",
        )
        for name in ("imu", "state", "target"):
            t = raw[name + "_board_ns"]
            span = slice(
                np.searchsorted(t, c.edge - 210 * MS) - 1,
                np.searchsorted(t, c.t + 600 * MS) + 1,
            )
            tl.real.check_clock(t[span], name)
            tl.real.check_values(raw[name][span], name)
    return raw, {a.tag: a for a in seq}


def trial(source, c, mu, queue, lag, origin):
    focus = c.t if origin == "grid" else c.edge
    begin = focus - lag * MS
    w = rep.cd.physical(
        rep.World(controller=rep.Controller(), delays_ms=delays(queue)), mu, 100
    )
    init = {}
    ages = {}
    for name in ("imu", "state"):
        clocks = source[name + "_board_ns"]
        j = np.searchsorted(clocks, begin, side="right") - 1
        age = begin - clocks[j]
        check(j >= 0 and 0 <= age <= tl.real.MAX_MS[name] * MS, "initial age")
        init[name] = source[name][[j]]
        ages[name + "_age_ms"] = float(age) / MS
    w.reset(**tl.real.observed_initial(init))
    n = lag * MS // STEP
    index = past_indices(source["target_board_ns"], begin, n + N, delays(queue))
    u = source["target"][index, np.arange(16), :6]
    rep.checksteps(w, u)
    np.testing.assert_array_equal(
        u,
        rep.command(source["target_board_ns"], source["target"], begin, n + N, w.delay),
    )
    pre = np.zeros(16, dtype=int)
    for cmd in u[:n]:
        pre += rep.advance(w, cmd)[0]
    state = np.r_[w.data.qpos, w.data.qvel]
    trace, _, _ = rep.rollout(w, u[n:], mu)
    trace.update(init=state, u=u[n:], pre_saturated=pre)
    return trace, dict(
        **ages,
        applied_sha=sha256(u.tobytes()).hexdigest(),
        sample_sha=sha256(index.tobytes()).hexdigest(),
        origin_ns=int(focus),
        initial_ns=int(begin),
        board_offset_ms=float(c.t - c.edge) / MS,
    )


def identity(k):
    return dict(zip(TAG.split(), k, strict=True))


def filename(k):
    return "_".join(map(str, k)) + ".npz"


def historical(k, c, d, raw):
    name, mu, q, lag, origin = k
    if origin != "grid" or q != "nominal":
        return 0
    stem = f"{name}_observed_native_{lag}_{round(10 * mu)}_100"
    old = load_trace(OLD / "raw" / (stem + ".npz"))
    check(d.keys() == old.keys(), "missing stored channels")
    for tag, y in d.items():
        a = old[tag]
        check(
            a.dtype == y.dtype and a.shape == y.shape and a.tobytes() == y.tobytes(),
            ("old trajectory mismatch", stem, tag),
        )
    return 1


def stats(k, c, raw, d, meta):
    focus = meta["origin_ns"]
    check(
        meta["initial_ns"] == focus - int(k[3]) * MS
        and focus == (c.t if k[-1] == "grid" else c.edge),
        "time source",
    )
    check(
        d["pose"].shape == (N + 1, 35)
        and d["clips"].shape == (N, 16)
        and d["u"].shape == (N, 16, 6)
        and all(np.isfinite(v).all() for v in d.values()),
        "incomplete simulated arrays",
    )
    scores = []
    per = []
    source = {}
    for channel in ("state", "imu"):
        t = raw[channel + "_board_ns"]
        mask = (t > focus) & (t <= focus + 600 * MS)
        dt = t[mask] - focus
        measured = raw[channel][mask]
        sim = rep.short.lookup(d["pose"], dt)
        source[channel] = (dt, measured, sim)
    t, q, s = source["state"]
    u, a, v = source["imu"]
    gyro = v[:, 32:35] - a[:, 3:6]
    rel = rep.short.lookup(d["yaw"][:, None], u)[:, 0]
    y = np.degrees(tl.real.yaw(a[:, 6:10]))
    diff = velocity_and_position(s) - np.c_[q[:, :12, 0], q[:, 12:, 1]]
    vel = s[:, 16:32] - q[:, :, 1]
    for (start, end, ix), (start2, end2, j) in zip(windows(t), windows(u), strict=True):
        check(
            start == start2 and end == end2 and ix.sum() >= 2 and j.sum() >= 2,
            "invalid window",
        )
        base = dict(**identity(k), source=c.status, start_ms=start, end_ms=end)
        err = diff[ix]
        omega = gyro[j]
        model = rel[j][-1] - rel[j][0]
        actual = y[j][-1] - y[j][0]
        z = slice(2 * start, 2 * end)
        joints = np.sqrt(np.mean(err**2, axis=0))
        row = dict(
            **base,
            measured_first_ms=u[j][0] / MS,
            measured_last_ms=u[j][-1] / MS,
            actual_deg=actual,
            sim_deg=model,
            yaw_delta_deg=model - actual,
            state_n=ix.sum(),
            imu_n=j.sum(),
            leg_rmse=tl.rms(err[:, :12]),
            wheel_rmse=tl.rms(err[:, 12:]),
            worst_leg=joints[:12].max(),
            worst_wheel=joints[12:].max(),
            gyro_x=tl.rms(omega[:, 0]),
            gyro_y=tl.rms(omega[:, 1]),
            gyro_z=tl.rms(omega[:, 2]),
            clips=d["clips"][z].sum(),
            pre_clips=d["pre_saturated"].sum(),
        )
        scores.append(row)
        for i, axis in enumerate(tl.NAMES):
            per.append(
                dict(
                    **base,
                    axis=axis,
                    unit="rad" if i < 12 else "rad/s",
                    rmse=joints[i],
                    peak=abs(err[:, i]).max(),
                    bias=err[:, i].mean(),
                    dq_rmse=tl.rms(vel[ix, i]),
                    clips=d["clips"][z, i].sum(),
                    pre_clips=d["pre_saturated"][i],
                    peak_effort=abs(d["torque"][z, i]).max(),
                )
            )
    ref = historical(k, c, d, raw)
    old = ""
    if k[-1] == "grid":
        m, axes = rep.compare(raw, c, d)
        close(axes, joints, "joint score")
        close(
            [row["leg_rmse"], row["wheel_rmse"], row["gyro_z"]],
            [m["leg_rad"], m["wheel_rad_s"], m["gyro_z_rad_s"]],
            "aggregate",
        )
        old = m["error_deg"]
    manifest = dict(
        **identity(k),
        source=c.status,
        **meta,
        old_series_match=ref,
        grid600_err=old,
        pre_clips=d["pre_saturated"].sum(),
        clips=d["clips"].sum(),
    )
    return manifest, scores, per


def init(data, folder):
    global context, dest
    context = data
    dest = folder


def run_one(k):
    raw, events = context
    c = events[k[0]]
    d, meta = trial(raw, c, *k[1:])
    tables = stats(k, c, raw, d, meta)
    with (dest / filename(k)).open("xb") as f:
        np.savez_compressed(f, **d)
    return tables


def execute(folder, workers):
    data = checked_data()
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(data, folder)
    ) as pool:
        results = list(pool.map(run_one, jobs()))
    for index, name in enumerate(["manifest", "windows", "axes"]):
        records = (
            [y[index] for y in results]
            if not index
            else [r for y in results for r in y[index]]
        )
        tl.table(folder / (name + ".csv"), records)
        print(name, len(records), flush=True)


if __name__ == "__main__":
    execute(ROOT / sys.argv[1], int(sys.argv[2]))
