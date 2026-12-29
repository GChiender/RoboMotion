"""Independent clock check. Controller actions at 50 Hz, measurements at their native timestamps."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from core_v01.world import World
from core_v01 import real
from core_v02.controller import Controller as Original
from core_v03.controller import Controller as Initial
from core_v03.continuous import Controller
from signals import (
    HERE,
    NAMES,
    PAIRS,
    need,
    dominant,
    phase_delta,
    reference,
    recording,
    digest,
)
from validation import table, read, write, save, utc
import recheck

OUT = HERE / "native"
TICK = 500000
VERSIONS = {"v02": Original, "v03": Initial, "v031": Controller}


def sample(values, ns):
    need(
        ns.ndim == 1 and np.all(ns >= 0) and np.all(ns <= (len(values) - 1) * TICK),
        "outside simulation",
    )
    left, frac = np.divmod(ns, TICK)
    f = frac[:, None] / TICK
    return values[left] * (1 - f) + values[np.minimum(left + 1, len(values) - 1)] * f


def common(delta):
    z = np.exp(1j * np.deg2rad(delta))
    center = np.mean(z)
    bias = float(np.degrees(np.angle(center)))
    return dict(
        offset_deg=bias,
        concentration=float(abs(center)),
        centered_mae_deg=float(
            np.mean(abs(np.degrees(np.angle(z * center.conjugate()))))
        ),
    )


def stored(which, key):
    if which == "v02":
        return reference(key)
    src = (HERE / "validation" if which == "v03" else recheck.OUT) / "turns"
    label = PAIRS[key]
    return real.checked(
        src / (label + ".npz"), read(src / (label + ".json"))["file_sha256"]
    )


def dense(d, v, controller):
    w = World(controller=controller())
    w.reset(**real.observed_initial(d))
    n = len(d["board_ns"])
    logs = np.empty((40 * n + 1, 19))

    def capture(m, x):
        a = logs[w.tick]
        a[:12] = x.qpos[w.qi[:12]]
        a[12:16] = x.qvel[w.vi[12:]]
        a[16:] = x.qvel[3:6]

    capture(w.model, w.data)
    w.contact_callback = capture
    mit = np.asarray([w.step(u) for u in d["u"]])
    for a, b in (
        (mit, v["mit"]),
        (logs[:-1:40, :12], v["q"][:, :12]),
        (logs[:-1:40, 12:16], v["dq"][:, 12:]),
        (logs[:-1:40, 16:], v["velocity"][:, 3:6]),
        (w.data.qpos, v["post_final_qpos"]),
        (w.data.qvel, v["post_final_qvel"]),
    ):
        np.testing.assert_array_equal(a, b)
    return logs


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def phases(sim, actual, t):
    f0, f = dominant(t, actual), dominant(t, sim)
    phase = phase_delta(t, actual, sim, f0, f)
    fixed = phase_delta(t, actual, sim, f0, f0)
    need(phase["pairs"] == 66, "phase pairs")
    return dict(
        feedback_hz=f0,
        simulation_hz=f,
        hz_diff=abs(f - f0),
        relative_deg=phase["relative_deg"],
        absolute_deg=phase["absolute_deg"],
        fixed_hz_absolute_deg=fixed["absolute_deg"],
        **common(phase["phase_deg"]),
    )


def segments(d, v, version, key):
    grid = d["board_ns"]
    actual = np.degrees(d["measured_yaw_rad"])
    yaw = np.degrees(v["yaw"] - v["yaw"][0])
    err = yaw - actual
    rows = []
    for i, (lo, hi) in enumerate(d["edges_ns"]):
        next_t = d["edges_ns"][i + 1, 0] if i == 0 else grid[-1]
        cuts = grid.searchsorted([lo, lo + 10**9, hi - 10**9, hi, next_t])
        label = PAIRS[key].split("-")[i]
        for phase, a, b in zip(
            ["entry", "middle", "release", "after"], cuts[:-1], cuts[1:], strict=True
        ):
            rows.append(
                dict(
                    version=version,
                    window=label,
                    phase=phase,
                    start_index=int(a),
                    stop_index=int(b),
                    elapsed_s=float((grid[b] - grid[a]) * 1.0e-9),
                    real_deg=float(actual[b] - actual[a]),
                    sim_deg=float(yaw[b] - yaw[a]),
                    start_error=float(err[a]),
                    error_increment=float(err[b] - err[a]),
                    end_error=float(err[b]),
                    local_rmse_deg=rms(err[a : b + 1] - err[a]),
                    pair_rmse_deg=rms(err[a : b + 1]),
                    rate_bias_deg_s=float((err[b] - err[a]) / (b - a) / 0.02),
                )
            )
    need(
        abs(
            sum(r["error_increment"] for r in rows)
            - (err[-1] - err[rows[0]["start_index"]])
        )
        < 1.0e-8,
        "yaw accounting",
    )
    return rows


def evaluate(job):
    version, key = job
    raw = real.checked(real.MEASURED, real.SHA)
    order = [list(raw["joint_names"]).index(n) for n in NAMES]
    d, v = recording(key), stored(version, key)
    dense_sim = dense(d, v, VERSIONS[version])
    first = d["board_ns"][0]
    rows = []
    series = {}
    for name, (lo, hi) in zip(PAIRS[key].split("-"), d["edges_ns"], strict=True):

        def view(stream):
            times = raw[stream + "_board_ns"]
            k = (times >= lo + 10**9) & (times < hi - 10**9)
            real.check_clock(times[k], stream)
            real.check_values(raw[stream][k], stream)
            return times[k] - first, raw[stream][k]

        ns, meas = view("state")
        nt, request = view("target")
        ni, imu = view("imu")
        tt = (ns - (lo - first)) * 1.0e-9
        actual = np.c_[meas[:, order[:12], 0], meas[:, order[12:], 1]]
        sim = sample(dense_sim[:, :16], ns)
        estimate = sample(dense_sim[:, 16:], ni)
        err = sim - actual
        ref = phases(sim[:, :12], actual[:, :12], tt)
        wheel = v["mit"][nt // 20_000_000, 12:, 1]
        e = wheel - request[:, order[12:], 1]
        by_axis = real.rms(err)
        half = [
            phases(sim[j, :12], actual[j, :12], tt[j])
            for j in np.array_split(np.arange(len(tt)), 2)
        ]
        row = dict(
            label=name,
            version=version,
            states=len(ns),
            imu=len(ni),
            targets=len(nt),
            **ref,
            leg=rms(err[:, :12]),
            wheel=rms(err[:, 12:]),
            wheel_mae_mean=float(np.mean(abs(e.mean(0)))),
            wheel_cmd_rmse=rms(e),
            gyro_z=rms(estimate[:, 2] - imu[:, 5]),
            gyro_xyz=rms(estimate - imu[:, 3:6]),
            leg_worst=float(np.max(by_axis[:12])),
            wheel_worst=float(np.max(by_axis[12:])),
            rmse_axes=by_axis.tolist(),
            halves=half,
        )
        rows.append(row)
        series.update(
            {
                name + "_" + suffix: val
                for suffix, val in dict(
                    state_dt_ns=ns,
                    state=actual,
                    sim=sim,
                    target_dt_ns=nt,
                    wheel=wheel,
                    target=request[:, order[12:], 1],
                    imu_dt_ns=ni,
                    gyro=imu[:, 3:6],
                    sim_gyro=estimate,
                ).items()
            }
        )
    return job, rows, segments(d, v, version, key), series


def run():
    pin = recheck.passed()
    jobs = [(which, key) for which in VERSIONS for key in PAIRS]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(evaluate, jobs))
    rows = []
    angle = []
    groups = {}
    for (version, key), measure, parts, series in results:
        rows.extend(measure)
        angle.extend(parts)
        groups[version + "_" + key] = series
    criteria = ["hz_diff", "relative_deg", "wheel_mae_mean", "wheel", "leg"]
    issues = []
    for label in ("D04", "D05", "D06", "D07"):
        trio = {d["version"]: d for d in rows if d["label"] == label}
        issues.extend(
            [f"{label}.{k}" for k in criteria if not trio["v031"][k] < trio["v02"][k]]
        )
        print(
            label,
            [round(trio["v031"][k], 5) for k in criteria + ["gyro_z", "offset_deg"]],
        )
    OUT.mkdir(exist_ok=False)
    for stem, data in groups.items():
        save(OUT / (stem + ".npz"), data)
    write(OUT / "windows.json", rows)
    table(
        OUT / "原频复核.csv",
        [
            {k: v for k, v in d.items() if k not in ("rmse_axes", "halves")}
            for d in rows
        ],
    )
    table(OUT / "偏航分段.csv", angle)
    write(OUT / "yaw.json", angle)
    write(
        OUT / "index.json",
        dict(
            end=utc(),
            inputs=pin,
            source=digest(Path(__file__)),
            measurement_sha=real.SHA,
            issues=issues,
            training_samples=0,
            physics_tick_ns=TICK,
            files={p.name: digest(p) for p in OUT.iterdir()},
        ),
    )
    print("native issues", issues)


def verify():
    index = read(OUT / "index.json")
    need(
        index["inputs"] == recheck.passed()
        and index["source"] == digest(Path(__file__))
        and index["measurement_sha"] == real.SHA,
        "native source changed",
    )
    for name, sha in index["files"].items():
        need(digest(OUT / name) == sha, "modified " + name)
    need(
        len(read(OUT / "windows.json")) == 12 and len(read(OUT / "yaw.json")) == 48,
        "incomplete native",
    )
    return index["issues"]


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        run()
    else:
        print(verify())
