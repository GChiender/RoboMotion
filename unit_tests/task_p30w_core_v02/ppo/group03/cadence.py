"""Check gait timing independently of IMU on recorded, uninterrupted turn windows."""

import json
import csv
import sys
import numpy as np

from core_v01 import real
from group02.run import digest, ensure, write
from group03.temporal import ROOT, FINAL


def window(ticks, values, key, lo, hi):
    ensure(len(ticks) == len(values) and np.all(np.diff(ticks) > 0), "stream order")
    keep = (ticks >= lo) & (ticks < hi)
    t = ticks[keep]
    real.check_clock(t, key)
    limit = real.MAX_MS[key] * 10**6
    ensure(t[0] - lo <= limit and hi - t[-1] <= limit, "boundary gap")
    real.check_values(values[keep], key)
    return (t - lo) * 1e-9, values[keep]


def peak(t, q):
    """Non-DC peak of summed leg spectra. No IMU values in this estimator."""
    ensure(
        q.shape == (len(t), 12)
        and len(t) > 30
        and np.isfinite(q).all()
        and np.all(np.diff(t) > 0),
        "need ordered 12-axis leg positions",
    )
    uniform, dt = np.linspace(t[0], t[-1], len(t), retstep=True)
    y = np.column_stack([np.interp(uniform, t, v) for v in q.T])
    ensure(np.ptp(y, axis=0).max() > 1e-12, "no motion")
    y = (y - y.mean(axis=0)) * np.hanning(len(t))[:, None]
    # Padding refines grid placement, not the resolving power of an eight-second record.
    nfft = 1 << int(np.ceil(np.log2(len(t) * 8)))
    energy = (abs(np.fft.rfft(y, nfft, axis=0)) ** 2).sum(1)
    i = int(energy[1:].argmax() + 1)
    ensure(i < len(energy) - 1, "maximum at Nyquist")
    left, center, right = energy[i - 1 : i + 2]
    ensure(2 * center > left + right, "flat peak")
    offset = 0.5 * (right - left) / (2 * center - left - right)
    return dict(
        hz=float((i + offset) / (dt * nfft)),
        resolution=float(1 / (len(t) * dt)),
        count=len(t),
    )


def amplitude(t, y, f):
    ensure(f > 0 and f < 0.5 / np.max(np.diff(t)), "out of band")
    phi = 2 * np.pi * t * f
    x = np.column_stack((np.ones(len(t)), np.sin(phi), np.cos(phi)))
    coeff, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    ensure(rank == 3, "rank")
    return np.hypot(coeff[1], coeff[2]).tolist()


def measured(t_cmd, cmd, t_joint, joints, t_imu, yaw_rate):
    nominal = peak(t_cmd, cmd[:, :12])
    matched = peak(t_joint, joints[:, :12])
    freq = nominal["hz"]
    return dict(
        target=nominal,
        feedback=matched,
        max_target_ms=float(np.diff(t_cmd).max() * 1000),
        max_feedback_ms=float(np.diff(t_joint).max() * 1000),
        max_imu_ms=float(np.diff(t_imu).max() * 1000),
        fundamental_hz=freq,
        fifth_hz=5 * freq,
        gyro_amplitude={
            str(k): amplitude(t_imu, yaw_rate, k * freq) for k in (1, 2, 3, 5)
        },
        amp_9_5=amplitude(t_imu, yaw_rate, 9.5),
        target_amp5=amplitude(t_cmd, cmd, 5 * freq),
        feedback_amp5=amplitude(t_joint, joints, 5 * freq),
    )


def grid(values):
    return np.column_stack([values[:, :12, 0], values[:, 12:, 1]])


def orders(t, legs, wz):
    f = peak(t, legs)["hz"]
    a = [amplitude(t, wz, f * n) for n in range(1, 8)]
    return dict(frequency=f, amplitude=a, largest=int(np.argmax(a) + 1))


def compare_axes(actual, sim):
    ensure(
        actual.ndim == 2
        and actual.shape == sim.shape
        and actual.shape[1] == 16
        and len(actual) > 0,
        "missing axis",
    )
    ensure(np.isfinite(actual).all() and np.isfinite(sim).all(), "non-finite signal")
    errors = np.sqrt(np.mean((actual - sim) ** 2, axis=0))
    i, j = int(np.argmax(errors[:12])), 12 + int(np.argmax(errors[12:]))
    return dict(
        per_axis=errors.tolist(),
        worst_leg=real.AXES[i],
        worst_leg_rad=float(errors[i]),
        worst_wheel=real.AXES[j],
        worst_wheel_rad_s=float(errors[j]),
    )


def compare(t, d, k, sim_q, sim_velocity):
    ref = d["factory_sim"][k]
    factory = np.column_stack([ref[:, 10:22], ref[:, 38:42]])
    actual = grid(d["state"][k])
    realgyro = d["imu"][k, 3:6]
    out = {}
    for key, u, w in [
        ("measured", actual, realgyro),
        ("factory", factory, ref[:, 7:10]),
        ("analytic", sim_q, sim_velocity),
    ]:
        cuts = np.array_split(np.arange(len(t)), 2)
        row = dict(
            full=orders(t, u[:, :12], w[:, 2]),
            halves=[orders(t[x], u[x, :12], w[x, 2]) for x in cuts],
        )
        row["amp5"] = amplitude(t, u, 5 * row["full"]["frequency"])
        if key != "measured":
            row.update(compare_axes(actual, u))
            row["gyro_rmse_rad_s"] = np.sqrt(
                np.mean((realgyro - w) ** 2, axis=0)
            ).tolist()
        out[key] = row
    return out


def table(result):
    yield [
        "case",
        "simulation",
        "joint",
        "rmse",
        "unit",
        "measured_amp_at_5x",
        "simulated_amp_at_5x",
    ]
    for r in result["windows"]:
        for key in ("factory", "analytic"):
            row = r["aligned50"][key]
            for i, axis in enumerate(result["axes"]):
                yield [
                    r["case"],
                    key,
                    axis,
                    str(row["per_axis"][i]),
                    result["units"][i],
                    str(r["aligned50"]["measured"]["amp5"][i]),
                    str(row["amp5"][i]),
                ]


def inspect():
    raw = real.checked(real.MEASURED, real.SHA)
    ensure(
        list(raw["joint_names"]).count(real.AXES[0]) == 1
        and sorted(raw["joint_names"]) == sorted(real.AXES),
        "axes",
    )
    for key in ("state", "target"):
        ensure(
            raw[key + "_fields"][:2].tolist() == ["position", "velocity"],
            "joint schema",
        )
    ensure(raw["imu_fields"][5] == "wz", "gyro z schema")
    order = [list(raw["joint_names"]).index(name) for name in real.AXES]
    old = ROOT.parents[2] / "task_p30w_core_v01/real/v01"
    meta = json.loads((old / "metrics.json").read_text())
    manifest = json.loads((FINAL / "run.json").read_text())
    result = []
    for which, pair in [("first", "D04-D05"), ("second", "D06-D07")]:
        d = real.checked(old / (which + ".npz"), meta["pairs"][which]["trace_sha256"])
        s = real.checked(FINAL / (pair + ".npz"), manifest["files"][pair + ".npz"])
        np.testing.assert_array_equal(real.reference(which, d), d["factory_sim"])
        ticks = d["board_ns"]
        ensure(
            s["axes"].tolist() == real.AXES == d["axis_names"].tolist(), "axis mismatch"
        )
        np.testing.assert_array_equal(s["command"], d["u"])
        np.testing.assert_array_equal(ticks - ticks[0], s["t_ns"])
        for key in ("target", "state", "imu"):
            t = raw[key + "_board_ns"]
            idx = real.prior(t, ticks)
            np.testing.assert_array_equal(t[idx], d[key + "_ns"])
            dat = raw[key][idx]
            np.testing.assert_array_equal(
                dat if key == "imu" else dat[:, order], d[key]
            )
        for label, (lo, hi) in zip(pair.split("-"), d["edges_ns"], strict=True):
            lo += 10**9
            hi -= 10**9
            sensors = {
                name: window(raw[name + "_board_ns"], raw[name], name, lo, hi)
                for name in ("target", "state", "imu")
            }
            tc, c = sensors["target"]
            tj, j = sensors["state"]
            ti, y = sensors["imu"]
            native = measured(tc, grid(c[:, order]), tj, grid(j[:, order]), ti, y[:, 5])
            k = (ticks >= lo) & (ticks < hi)
            t = (ticks[k] - lo) * 1e-9
            # Simulation target is computed from pre-step feedback; no lag inferred.
            q = np.column_stack([s["q"][k, :12], s["dq"][k, 12:]])
            sim = measured(t, grid(s["mit"][k]), t, q, t, s["velocity"][k, 5])
            result.append(
                dict(
                    case=label,
                    native=native,
                    analytic=sim,
                    aligned50=compare(t, d, k, q, s["velocity"][k, 3:]),
                    span_from_first_target_s=[
                        float((edge - raw["target_board_ns"][0]) * 1e-9)
                        for edge in (lo, hi)
                    ],
                )
            )
    gaps = []
    for key in ("imu", "target", "state"):
        t = raw[key + "_board_ns"]
        intervals = np.diff(t)
        for ix in np.nonzero(intervals > real.MAX_MS[key] * 10**6)[0]:
            start = (t[ix] - raw["target_board_ns"][0]) * 1e-9
            end = (t[ix + 1] - raw["target_board_ns"][0]) * 1e-9
            ensure(
                all(
                    end <= r["span_from_first_target_s"][0]
                    or start >= r["span_from_first_target_s"][1]
                    for r in result
                ),
                "gap in analysis",
            )
            gaps.append(
                dict(
                    stream=key, offset_s=float(start), dt_ms=float(intervals[ix] * 1e-6)
                )
            )
    return dict(
        raw_sha256=real.SHA,
        factory_sha256=real.ARCHIVES,
        program_sha256=digest(ROOT / "cadence.py"),
        axes=real.AXES,
        units=["rad"] * 12 + ["rad/s"] * 4,
        gaps_outside_windows=gaps,
        windows=result,
    )


if __name__ == "__main__":
    result = inspect()
    path = ROOT / "D04-D07逐轴.csv"
    if sys.argv[1:] == ["--save-local"]:
        with path.open("x", encoding="utf-8-sig", newline="") as out:
            csv.writer(out).writerows(table(result))
        write(ROOT / "cadence.json", result)
    if path.exists() or sys.argv[1:] == ["--verify"]:
        with path.open(encoding="utf-8-sig", newline="") as f:
            ensure(list(csv.reader(f)) == list(table(result)), "axis table mismatch")
    print(json.dumps(result, indent=2, allow_nan=False))
