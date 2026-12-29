"""B3/C1/C2 paired interventions, never transmit inputs to any robot."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
import timeline as tl
import short
import contact_diag as cd
from core_v01 import real
from core_v01.world import World
from core_v03.idle import Controller
from restart_map import yaw

TICK = short.TICK
N = tl.H * 40
VARIANTS = ("base", "kd", "wheel_v", "wheel_ff", "wheels", "legs", "joint", "native")
SURFACES = ((0.7, 100), (0.5, 100), (0.9, 100), (0.7, 3))


def substitute(ref, sample, key, delay):
    tl.need(key in VARIANTS and ref.shape == sample.shape, "invalid substitution")
    out = ref.copy()
    if key in ("legs", "joint", "native"):
        out[:, :12] = sample[:, :12]
    if key in ("wheels", "joint", "native"):
        out[:, 12:] = sample[:, 12:]
    if key in ("kd", "wheel_v", "wheel_ff"):
        j = dict(kd=4, wheel_v=1, wheel_ff=2)[key]
        out[:, 12:, j] = sample[:, 12:, j]
    inflight = np.arange(len(out))[:, None] < delay[None, :]
    out[inflight] = ref[inflight]
    return out


def command(times, rows, start, n, delay, grid=False):
    ticks = start + TICK * np.arange(n)
    idx = short.indices(times, ticks, delay)
    ages = ticks[:, None] - TICK * delay - times[idx]
    tl.need(
        ages.min() >= 0 and ages.max() <= (20 if grid else 4) * tl.MS, "stale command"
    )
    return rows[idx, np.arange(16), :6]


def checksteps(w, inputs):
    tl.need(
        np.all(np.isfinite(inputs))
        and inputs.shape[1:] == (16, 6)
        and np.all((inputs[:, :, 5] > 0) & (inputs[:, :, 5] <= w.limits))
        and np.all(inputs[:, :, 3:5] >= 0),
        "unsafe input",
    )


def advance(w, u):
    d = w.data
    q, v, ff, kp, kd, cap = u.T
    tau = ff + kp * (q - d.qpos[w.qi]) + kd * (v - d.qvel[w.vi])
    d.ctrl[w.ai] = np.clip(tau, -cap, cap)
    mj.mj_step(w.model, d)
    return abs(tau) > cap, d.ctrl[w.ai].copy()


def nominal(cases):
    """Capture matched states and dense baseline including time before a snapped release."""
    snaps = {}
    checks = []
    for group in [cases[:1], cases[1:]]:
        if not group:
            continue
        d = group[0].d
        base = group[0].sim
        w = World(controller=Controller())
        w.reset(**real.observed_initial(d))
        watch = {c.off: c for c in group}
        dense = []

        def record(m, data):
            dense.append(yaw(data))

        dense.append(yaw(w.data))
        w.contact_callback = record
        for i, u in enumerate(d["u"]):
            if i in watch:
                w.contact_callback = None
                snaps[watch[i].tag] = deepcopy(w)
                w.contact_callback = record
            np.testing.assert_array_equal(w.data.qpos[:7], base["base"][i])
            np.testing.assert_array_equal(w.data.qvel[:6], base["velocity"][i])
            np.testing.assert_array_equal(w.data.qpos[w.qi], base["q"][i])
            np.testing.assert_array_equal(w.data.qvel[w.vi], base["dq"][i])
            mit = w.step(u)
            np.testing.assert_array_equal(mit, base["mit"][i])
            np.testing.assert_array_equal(w.saturation, base["saturation"][i])
        np.testing.assert_array_equal(w.data.qvel, base["post_final_qvel"])
        np.testing.assert_array_equal(w.data.qpos, base["post_final_qpos"])
        angles = np.degrees(np.unwrap(dense))
        for c in group:
            checks.append((c.tag, d["board_ns"][0], angles))
    return snaps, checks


def native_angles(raw, cases, checks):
    rows = []
    for (label, t0, angles), c in zip(checks, cases, strict=True):
        tl.need(label == c.tag, "wrong segment")
        t = raw["imu_board_ns"]
        landmarks = np.r_[0, 200, 400, 600] * tl.MS
        ii = real.prior(t, c.edge + landmarks)
        # Keep 64-bit integer epochs until after subtraction.
        sim = short.lookup(angles[:, None], t[ii] - t0)[:, 0]
        measured = np.degrees(real.yaw(raw["imu"][ii, 6:10]))
        for ms, i, a, b in zip(
            landmarks, ii, sim - sim[0], measured - measured[0], strict=True
        ):
            rows.append(
                dict(
                    event=label,
                    ms=ms / tl.MS,
                    actual_ms=(t[i] - c.edge) / tl.MS,
                    measured_deg=b,
                    sim_deg=a,
                    error_deg=a - b,
                )
            )
    return rows


def anchored(raw, c, lag, mu, ratio, grid):
    w = cd.physical(World(controller=Controller()), mu, ratio)
    orig = c.t - lag * tl.MS
    state = real.prior(raw["state_board_ns"], np.array([orig]))[0]
    imu = real.prior(raw["imu_board_ns"], np.array([orig]))[0]
    # Both come from the past tick. Linear velocity is unobserved.
    w.reset(
        **real.observed_initial(
            dict(state=raw["state"][[state]], imu=raw["imu"][[imu]])
        )
    )
    pre = lag * 2
    if grid:
        u = command(c.d["board_ns"], c.d["target"], orig, N + pre, w.delay, True)
    else:
        u = command(raw["target_board_ns"], raw["target"], orig, N + pre, w.delay)
    checksteps(w, u)
    sat = np.zeros(16, dtype=int)
    for row in u[:pre]:
        sat += advance(w, row)[0]
    return w, u[pre:], sat


def rollout(w, u, mu):
    checksteps(w, u)
    tl.need(len(u) == N, "wrong duration")
    n = N // 3
    pose = np.zeros((N + 1, 35))
    z = np.zeros(N + 1)
    effort = np.zeros((N, 16))
    clips = np.zeros((N, 16), dtype=bool)
    rows = []
    stats = []
    trace = []

    def snapshot(i):
        d = w.data
        z[i] = yaw(d)
        pose[i, :16] = d.qpos[w.qi]
        pose[i, 16:32] = d.qvel[w.vi]
        pose[i, 32:] = d.qvel[3:6]

    snapshot(0)
    time = w.data.time
    for span in range(3):
        running = cd.Interval(w, mu)
        for i in range(n * span, n * (span + 1)):
            v = w.data.qvel.copy()
            clips[i], effort[i] = advance(w, u[i])
            running.add(w.model, w.data, v)
            snapshot(i + 1)
        diag, axes, log = running.finish(w)
        stats.append(dict(begin_ms=span * 200, **diag))
        rows.extend(dict(begin_ms=span * 200, **item) for item in axes)
        trace.append(log)
    tl.need(
        not any(x.number for x in w.data.warning)
        and np.isfinite(pose).all()
        and abs(w.data.time - time - 0.6) < 1e-8,
        "integration",
    )
    return (
        dict(
            pose=pose,
            yaw=np.degrees(np.unwrap(z) - z[0]),
            torque=effort,
            clips=clips,
            contact=np.vstack(trace),
        ),
        stats,
        rows,
    )


def compare(raw, c, trial):
    pose = trial["pose"]
    o = c.off
    actual = c.y[o : o + tl.H + 1] - c.y[o]
    z = trial["yaw"][::40]
    metrics = {}
    for tag in ["state", "imu"]:
        time = raw[tag + "_board_ns"]
        sel = (time > c.t) & (time <= c.t + tl.H * tl.DT)
        sim = short.lookup(pose, time[sel] - c.t)
        truth = raw[tag][sel]
        if tag == "state":
            legs = sim[:, :12] - truth[:, :12, 0]
            wheels = sim[:, 28:32] - truth[:, 12:, 1]
            metrics.update(
                leg_rad=tl.rms(legs), wheel_rad_s=tl.rms(wheels), state_n=len(legs)
            )
            axes = np.sqrt(np.mean(np.c_[legs, wheels] ** 2, axis=0))
        else:
            rates = sim[:, 32:] - truth[:, 3:6]
            metrics.update(
                gyro_z_rad_s=tl.rms(rates[:, 2]),
                gyro_xyz_rad_s=tl.rms(rates),
                imu_n=len(rates),
            )
    metrics.update(
        actual_deg=actual[-1],
        sim_deg=z[-1],
        error_deg=z[-1] - actual[-1],
        yaw_rmse_deg=tl.rms(z - actual),
        at_200_error_deg=z[10] - actual[10],
        at_400_error_deg=z[20] - actual[20],
        at_360_error_deg=z[18] - actual[18],
        clips=trial["clips"].sum(),
        peak_wheel_torque_Nm=abs(trial["torque"][:, 12:]).max(),
    )
    return metrics, axes


def matched(c, raw, snap, key):
    w = deepcopy(snap)
    ref = command(c.d["board_ns"], c.sim["mit"], c.t, N, w.delay, True)
    sample = (
        command(raw["target_board_ns"], raw["target"], c.t, N, w.delay)
        if key == "native"
        else command(c.d["board_ns"], c.d["target"], c.t, N, w.delay, True)
    )
    # At these instants the analytic leg cap is 110. Never raise it on reference swaps.
    x = substitute(ref, sample, key, w.delay)
    x[:, :, 5] = np.minimum(ref[:, :, 5], x[:, :, 5])
    return w, x


def match_base(c, trial):
    s = slice(c.off, c.off + tl.H + 1)
    for sl, name in [
        (slice(0, 16), "q"),
        (slice(16, 32), "dq"),
        (slice(32, None), "velocity"),
    ]:
        np.testing.assert_array_equal(
            trial["pose"][::40, sl],
            c.sim[name][s, 3:6] if name == "velocity" else c.sim[name][s],
        )
    np.testing.assert_allclose(
        trial["yaw"][::40], c.z[s] - c.z[c.off], rtol=0, atol=1e-10
    )


def jobs():
    for i in range(5):
        for key in VARIANTS:
            yield (i, "same", key, 0, 0.7, 100)
        for mu, ratio in SURFACES[1:]:
            yield (i, "same", "base", 0, mu, ratio)
        for lag, (mu, ratio), sampling in product(
            (0, 200), SURFACES, ("native", "grid50")
        ):
            yield (i, "observed", sampling, lag, mu, ratio)


def init_worker(local, data_dir):
    global sources, folder
    sources = local
    folder = data_dir


def investigate(job):
    raw, cases, snaps = sources
    i, anchor, key, lag, mu, ratio = job
    c = cases[i]
    if anchor == "same":
        w, u = matched(c, raw, snaps[c.tag], key)
        cd.physical(w, mu, ratio)
        pre = np.zeros(16, dtype=int)
    else:
        w, u, pre = anchored(raw, c, lag, mu, ratio, key == "grid50")
    initial = np.r_[w.data.qpos, w.data.qvel]
    trial, spans, wheels = rollout(w, u, mu)
    if anchor == "same" and key == "base" and mu == 0.7 and ratio == 100:
        match_base(c, trial)
    m, axes = compare(raw, c, trial)
    stem = f"{c.tag}_{anchor}_{key}_{lag}_{round(10 * mu)}_{ratio}"
    head = dict(
        event=c.tag, source=anchor, key=key, preroll_ms=lag, mu=mu, ratio=ratio, id=stem
    )
    path = folder / "raw" / (stem + ".npz")
    with path.open("xb") as f:
        np.savez_compressed(f, **trial, init=initial, u=u, pre_saturated=pre)
    detail = dict(
        **head,
        **m,
        pre_clips=pre.sum(),
        peak_leg_cap=u[:, :12, 5].max(),
        min_leg_cap=u[:, :12, 5].min(),
        first_cmd_time_ns=c.t,
    )
    per = [
        dict(
            **head,
            axis=name,
            rmse=value,
            unit="rad" if j < 12 else "rad/s",
            clips=trial["clips"][:, j].sum(),
            pre_clips=pre[j],
            peak_torque_Nm=abs(trial["torque"][:, j]).max(),
        )
        for j, (name, value) in enumerate(zip(tl.NAMES, axes, strict=True))
    ]
    return (
        detail,
        per,
        [dict(**head, **z) for z in spans],
        [dict(**head, **z) for z in wheels],
    )


def run(out, workers):
    (out / "raw").mkdir(exist_ok=False, parents=True)
    raw, cases = tl.load()
    sims, ys = nominal(cases)
    tl.table(out / "原频IMU对齐.csv", native_angles(raw, cases, ys))
    data = (raw, cases, sims)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init_worker, initargs=(data, out)
    ) as pool:
        result = list(pool.map(investigate, jobs()))
    details, axes, spans, wheels = zip(*result, strict=True)
    pairs = [r for block in spans for r in block]
    tl.table(out / "制动回放.csv", details)
    tl.table(out / "制动逐轴.csv", [r for block in axes for r in block])
    tl.table(out / "动量核对.csv", pairs)
    tl.table(out / "轮地分解.csv", [r for block in wheels for r in block])
    tl.dump(
        out / "integrity.json",
        dict(
            mujoco=mj.__version__,
            contact_fields=cd.FIELDS,
            dt_s=cd.TICK,
            trajectory_matches=5,
            step_matches=sum(len(c.d["board_ns"]) for c in [cases[0], cases[1]]),
            trials=len(result),
            intervals=len(pairs),
            substeps=len(pairs) * 400,
            clips=sum(r["clips"] for r in details),
            pre_clips=sum(r["pre_clips"] for r in details),
            limits={
                k: max(abs(r[k]) for r in pairs)
                for k in [
                    "peak_force_N",
                    "peak_moment_Nm",
                    "dL_residual_Nms",
                    "dp_residual_Ns",
                    "max_usage",
                ]
            },
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
