"""Raw MIT open-loop diagnostic. No controller actions, parameter fitting, or PPO."""

from pathlib import Path
import numpy as np
import mujoco
from core_v01 import real
from core_v01.world import World
from core_v01.controller import NAMES
from validation import (
    HERE,
    ROOT,
    PAIRS,
    need,
    write,
    table,
    utc,
    digest,
    save,
    recording,
)
from signals import windows

TICK = 500_000
MS = 1_000_000
HORIZON = np.array([20, 100, 200], dtype=np.int64)
DURATION = 200 * MS
OUT = HERE / "open_loop"
MODES = ("unchanged", "raw", "grid50")


def changes(raw):
    return np.flatnonzero(np.any(raw[1:, :, :6] != raw[:-1, :, :6], axis=(1, 2))) + 1


def indices(times, sample, delay):
    need(np.all(np.diff(times) > 0) and np.all(delay >= 0), "invalid clock/delay")
    target = sample[:, None] - TICK * delay
    return real.prior(times, target)


def lookup(y, times):
    # Only simulator outputs are interpolated. Never interpolate a real sensor,
    # and never access a later command at a decision instant.
    need(np.all(times >= 0) and np.all(times <= (len(y) - 1) * TICK), "extrapolation")
    a, rem = np.divmod(times, TICK)
    f = rem[:, None] / float(TICK)
    return y[a] + (y[np.minimum(a + 1, len(y) - 1)] - y[a]) * f


def torque(block, q, dq):
    q0, v0, ff, kp, kd, cap = block.T
    tau = ff + kp * (q0 - q) + kd * (v0 - dq)
    return np.clip(tau, -cap, cap), abs(tau) > cap


def read_pose(w):
    d = w.data
    return np.r_[d.qpos[w.qi][:12], d.qvel[w.vi][12:], d.qvel[3:6]]


def replay(w, init, source_t, source, t0, grid):
    w.reset(**init)
    n = DURATION // TICK
    log = np.empty((n + 1, 19))
    log[0] = read_pose(w)
    ticks = t0 + np.arange(n) * TICK
    idx = indices(source_t, ticks, w.delay)
    age = ticks[:, None] - TICK * w.delay - source_t[idx]
    need(age.min() >= 0 and age.max() <= (20 if grid else 4) * MS, "stale command")
    u = source[idx, np.arange(16), :6]
    need(np.all((u[:, :, 5] > 0) & (u[:, :, 5] <= w.limits)), "motor limit")
    clips = np.zeros(16, dtype=int)
    d = w.data
    for k, a in enumerate(u, 1):
        tau, sat = torque(a, d.qpos[w.qi], d.qvel[w.vi])
        clips += sat
        d.ctrl[w.ai] = tau
        mujoco.mj_step(w.model, d)
        log[k] = read_pose(w)
    need(
        abs(d.time - 0.2) < 1e-8
        and np.isfinite(log).all()
        and not any(e.number for e in d.warning),
        "integration",
    )
    return log, clips


def metrics(e):
    def rms(v):
        return float(np.sqrt(np.mean(v**2)))

    return dict(
        n=len(e),
        leg_rad=rms(e[:, :12]),
        wheel_rad_s=rms(e[:, 12:16]),
        gyro_z_rad_s=rms(e[:, -1]),
        gyro_xyz_rad_s=rms(e[:, 16:]),
    )


def run():
    w = World()
    need(w.model.opt.timestep == TICK * 1.0e-9, "timestep")
    data = real.checked(real.MEASURED, real.SHA)
    need(
        list(data["target_fields"])
        == [
            "position",
            "velocity",
            "effort",
            "stiffness",
            "damping",
            "max_effort",
            "heart",
        ],
        "MIT order",
    )
    order = [list(data["joint_names"]).index(name) for name in NAMES]
    t = {name: data[name + "_board_ns"] for name in ("imu", "state", "target")}
    state, target = (data[key][:, order] for key in ("state", "target"))
    imu = data["imu"]
    rows = []
    rates = {}
    offsets = []
    for pair, (name, labels) in enumerate(PAIRS.items()):
        d = recording(name)
        fresh, _ = real.window(data, pair)
        for key, val in fresh.items():
            np.testing.assert_array_equal(d[key], val)
        for label, (_seconds, mask) in zip(labels.split("-"), windows(d), strict=True):
            grid = d["board_ns"][mask]
            a, b = t["target"].searchsorted([grid[0], grid[-1]], side="right")
            span = t["target"][a:b]
            change = t["target"][a:b][changes(target[a:b])]
            rates[label] = dict(
                messages_hz=float(1e9 / np.diff(span).mean()),
                changed_hz=float(1e9 / np.diff(change).mean()),
                change_count=len(change),
                messages=len(span),
                interval_ms=np.percentile(np.diff(change) / MS, [0, 50, 100]).tolist(),
                caps_leg_Nm=np.unique(target[a:b, :12, 5]).tolist(),
            )
            # Every half second, select the last state at or before the board
            # tick. Anchor the simulation at that state's own timestamp.
            starts = real.prior(t["state"], grid[::25])
            for idx in starts:
                t0 = t["state"][idx]
                if t0 + DURATION > grid[-1]:
                    continue
                ip = real.prior(t["imu"], np.array([t0]))[0]
                need(0 <= t0 - t["imu"][ip] <= 10 * MS, "initial IMU age")
                init = real.observed_initial(
                    dict(state=state[idx : idx + 1], imu=imu[ip : ip + 1])
                )
                p, j = [real.prior(t[x], t0 + HORIZON * MS) for x in ("state", "imu")]
                ms = t["state"][p] - t0
                mg = t["imu"][j] - t0
                need(
                    np.all(
                        (HORIZON * MS - ms <= 4 * MS) & (HORIZON * MS - mg <= 10 * MS)
                    ),
                    "stale measurements",
                )
                actual = np.c_[state[p, :12, 0], state[p, 12:, 1], imu[j, 3:6]]
                initial = np.r_[init["q"][:12], init["dq"][12:], init["omega"]]
                estimates = [np.broadcast_to(initial, actual.shape)]
                saturations = []
                for grid50, clock, commands in (
                    (False, t["target"], target),
                    (True, d["board_ns"], d["target"]),
                ):
                    sim, clipped = replay(w, init, clock, commands, t0, grid50)
                    estimates.append(
                        np.c_[lookup(sim, ms)[:, :16], lookup(sim, mg)[:, 16:]]
                    )
                    saturations.append(clipped)
                offsets.append([int(t0 - t["imu"][ip]), ms, mg])
                rows.append((label, t0, actual, np.stack(estimates), saturations))
    labels, ns, actual, candidates, clips = map(np.array, zip(*rows, strict=True))
    base_age, mech_age, gyro_age = map(np.array, zip(*offsets, strict=True))
    errors = candidates - actual[:, None]
    scores = []
    for key in [*sorted(rates), "all"]:
        select = labels == key if key != "all" else np.ones(len(labels), bool)
        for i, mode in enumerate(MODES):
            for j, dt in enumerate(HORIZON):
                scores.append(
                    dict(
                        label=key,
                        mode=mode,
                        ms=int(dt),
                        **metrics(errors[select, i, j]),
                    )
                )
    OUT.mkdir(exist_ok=True)
    need(not any(OUT.iterdir()), "existing open-loop evidence")
    sha = save(
        OUT / "short.npz",
        dict(
            windows=labels,
            ns=ns,
            actual=actual,
            sim=candidates,
            clips=clips,
            observation_lag_ns=base_age,
            state_dt_ns=mech_age,
            gyro_dt_ns=gyro_age,
            modes=np.array(MODES),
            horizon_ms=HORIZON,
            axes=np.array([*NAMES, "wx", "wy", "wz"]),
        ),
    )
    table(OUT / "short.csv", scores)
    summary = dict(
        end=utc(),
        n=len(ns),
        source=real.SHA,
        script=digest(Path(__file__)),
        plant=digest(ROOT / "Tools/p30w_motion/core_v01/plant.xml"),
        estimates=rates,
        clips=clips.sum((0, 2)).tolist(),
        initial_imu_age_max_ms=float(base_age.max() / MS),
        observed_state_horizon_ms=[
            (mech_age.min(0) / MS).tolist(),
            (mech_age.max(0) / MS).tolist(),
        ],
        observed_gyro_horizon_ms=[
            (gyro_age.min(0) / MS).tolist(),
            (gyro_age.max(0) / MS).tolist(),
        ],
        aggregate=scores[-9:],
        sha256=sha,
        csv_sha256=digest(OUT / "short.csv"),
        training_samples=0,
        hardware_output=False,
    )
    write(OUT / "summary.json", summary)
    print(len(ns), rates, summary["clips"])
    for line in scores[-9:]:
        print(
            line["mode"],
            line["ms"],
            *[round(line[k], 5) for k in ("leg_rad", "wheel_rad_s", "gyro_z_rad_s")],
        )


if __name__ == "__main__":
    run()
