"""C-session negative control. All are marked aborted. No fitting or rollout training."""

from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from core_v01.__main__ import simulate
from core_v02.controller import Controller as Old
from core_v03.braking import Controller
from core_v03.continuous import Controller as Clock
from s2r_recovery import time_replay as tm
from signals import HERE, real, NAMES, need, digest, dominant, phase_delta, grid
from validation import read, write, table, save, utc
from native import rms

OUT = HERE / "slow"
FOLDER = (
    real.EXPERIMENT
    / "P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入"
)


def inputs(v):
    need(
        v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all() and not v[:, :2].any(),
        "not a spin",
    )
    j = np.flatnonzero(v[:, 2])
    need(
        len(j) > 0 and np.all(np.diff(j) == 1) and np.all(v[j, 2] == v[j[0], 2]),
        "not a single level",
    )
    return v.copy()


def gather(d, name, ticks):
    times = d[name + "_board_ns"]
    need(np.all(np.diff(times) > 0), "nonmonotone")
    i = real.prior(times, ticks)
    span = slice(i[0], i[-1] + 1)
    real.check_clock(times[span], name)
    real.check_values(d[name][span], name)
    need((ticks - times[i]).max() <= real.MAX_MS[name] * 1e6, "stale stream")
    return i


def check(key):
    d = tm.load(FOLDER / (tm.C[key] + ".npz"), False)
    record = read(HERE / "validation/turns/aborted_C.json")[key]
    need(
        digest(FOLDER / (tm.C[key] + ".npz")) == record["native_sha256"]
        and digest(d["path"]) == record["arbitration_sha256"],
        "aborted record",
    )
    seq = np.flatnonzero(d["cmd"][:, 2])
    first, last = d["cmd_board_ns"][seq[[0, -1]]]
    end = d["cmd_board_ns"][seq[-1] + 1]
    clocks = np.arange(first - 200000000, end + 1500000000, 20000000, dtype=np.int64)
    i = {s: gather(d, s, clocks) for s in real.MAX_MS}
    order = [tm.e.AXES.index(n) for n in NAMES]
    u = inputs(d["cmd"][i["cmd"]])
    a = dict(
        state=d["state"][i["state"]][:, order],
        imu=d["imu"][i["imu"]],
        target=d["target"][i["target"]][:, order],
    )
    need(np.max(abs(u[:, 2])) == abs(record["command"]), "source mismatch")
    rows = [(key, "walk", cmd) for cmd in u]
    k = (clocks >= first + 10**9) & (clocks < last - 10**9)
    t = (clocks[k] - first) * 1e-9
    actual = grid(a["state"][k])
    hz = dominant(t, actual[:, :12])
    records = []
    base = None
    traces = dict(
        measured=actual,
        observed_target=grid(a["target"][k]),
        gyro=a["imu"][k, 5],
        t=t,
        command=u,
        ns=clocks,
    )
    for name, C in (("v02", Old), ("v031", Clock), ("v032", Controller)):
        v = simulate(rows, real.observed_initial(a), controller=C())
        if name == "v031":
            base = v
        elif name == "v032":
            for field in v:
                np.testing.assert_array_equal(v[field], base[field])
        sim = np.c_[v["q"][k, :12], v["dq"][k, 12:]]
        w = v["velocity"][k, 5]
        ref = v["mit"][k, 12:, 1]
        target = a["target"][k, 12:, 1]
        f = dominant(t, sim[:, :12])
        phase = phase_delta(t, actual[:, :12], sim[:, :12], hz, f)
        stop = v["post_final_qvel"]
        records.append(
            dict(
                episode=key,
                status="aborted",
                model=name,
                n=len(t),
                command=record["command"],
                measured_hz_500=record["feedback_hz"],
                measured_hz_50=hz,
                sim_hz=f,
                hz_diff=abs(hz - f),
                gyro_native=record["gyro_mean"],
                gyro_50=float(a["imu"][k, 5].mean()),
                gyro_sim=float(w.mean()),
                gyro_rmse=rms(w - a["imu"][k, 5]),
                measured_q_std=record["feedback_q_std"],
                sim_q_std=float(sim[:, :12].std(0).mean()),
                leg=rms(sim[:, :12] - actual[:, :12]),
                wheel=rms(sim[:, 12:] - actual[:, 12:]),
                wheel_mae_mean=float(np.mean(abs((ref - target).mean(0)))),
                relative_deg=phase["relative_deg"],
                absolute_deg=phase["absolute_deg"],
                clips=int(v["saturation"][-1].sum()),
                speed=float(np.linalg.norm(stop[:3])),
                rate=float(np.linalg.norm(stop[3:6])),
                duration_request_s=float((end - first) * 1.0e-9),
                response_angle_deg=float(np.degrees(v["yaw"][-1] - v["yaw"][0])),
            )
        )
        traces[name + "_q_dq"] = sim
        traces[name + "_wz"] = w
        traces[name + "_wheels"] = ref
    return key, records, traces


def run():
    with ProcessPoolExecutor(4) as pool:
        cases = list(pool.map(check, tm.C))
    OUT.mkdir(exist_ok=False)
    all_rows = []
    for key, rows, traces in cases:
        save(OUT / (key + ".npz"), traces)
        all_rows.extend(rows)
        for row in rows[:2]:
            print(
                key,
                row["model"],
                *[
                    round(row[z], 4)
                    for z in (
                        "measured_hz_500",
                        "sim_hz",
                        "gyro_native",
                        "gyro_sim",
                        "leg",
                        "wheel",
                        "relative_deg",
                        "clips",
                    )
                ],
            )
    write(OUT / "results.json", all_rows)
    table(OUT / "中止慢转诊断.csv", all_rows)
    write(
        OUT / "index.json",
        dict(
            utc=utc(),
            source=digest(Path(__file__)),
            device="P30W-EXAMPLE",
            first_read="prior development",
            session="C",
            accepted_trials=0,
            training_samples=0,
            hardware_output=False,
            files={p.name: digest(p) for p in OUT.iterdir()},
        ),
    )


def verify():
    meta = read(OUT / "index.json")
    need(
        meta["source"] == digest(Path(__file__)) and meta["accepted_trials"] == 0,
        "source drift",
    )
    for k, h in meta["files"].items():
        need(digest(OUT / k) == h, k)
    return len(read(OUT / "results.json"))


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        run()
    else:
        print(verify())
