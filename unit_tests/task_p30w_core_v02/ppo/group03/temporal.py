"""Offline timing and sinusoidal diagnostics on saved signals. Never step a world."""

import json
import sys
import numpy as np

from core_v01 import real
from group02.run import digest, ensure, read, write
from group03.replay import ROOT, REPLAY, g2, verified_inputs

FINAL = ROOT.parents[1] / "final"
TICK = 0.02
GAIT = 1.9


def segments(error, shaped):
    ensure(
        shaped.shape == (*error.shape, 3)
        and np.isfinite(error).all()
        and np.isfinite(shaped).all(),
        "shape or finite",
    )
    ramp = (shaped != shaped[:, -1:]).any(axis=-1)
    ensure(not (ramp[:, 1:] & ~ramp[:, :-1]).any(), "target was left")
    energy = error.astype(float) ** 2
    return dict(
        ramp_count=ramp.sum(1).tolist(),
        total=error.size,
        ramp_share=float(energy[ramp].sum() / energy.sum()) if energy.sum() else None,
        ramp_rmse=float(np.sqrt(energy[ramp].mean())) if ramp.any() else None,
        at_target_rmse=float(np.sqrt(energy[~ramp].mean())),
    )


def design(t, hs):
    phase = 2 * np.pi * GAIT * t[:, None] * hs
    return np.column_stack((np.ones(len(t)), np.sin(phase), np.cos(phase)))


def forecast(signal, harmonics):
    """Fit first three seconds only. Preserve phase through the last two."""
    ensure(
        signal.shape == (250,) and np.isfinite(signal).all(), "need 5 seconds at 50 Hz"
    )
    x = design(np.arange(250) * TICK, harmonics)
    coeff, _, rank, _ = np.linalg.lstsq(x[:150], signal[:150], rcond=None)
    ensure(rank == x.shape[1], "collinear")
    residual = signal - x @ coeff
    amp = None
    if 5 in harmonics:
        k = harmonics.index(5) + 1
        amp = float(np.hypot(coeff[k], coeff[k + len(harmonics)]))
    return dict(
        coeff=coeff.tolist(),
        amp_9_5=amp,
        train_mse=float((residual[:150] ** 2).mean()),
        test_mse=float((residual[150:] ** 2).mean()),
    )


def tone(time_s, values):
    dt = np.diff(time_s)
    ensure(
        len(values) >= 50
        and values.shape == time_s.shape
        and np.isfinite(values).all()
        and np.all(dt > 0)
        and np.max(dt) <= 1.5 * np.median(dt)
        and np.max(dt) <= 0.03,
        "time gap or non-finite trace",
    )
    x = design(time_s - time_s[0], [5])
    b, _, rank, _ = np.linalg.lstsq(x, values, rcond=None)
    ensure(rank == 3, "rank")
    v = np.var(values)
    return dict(
        n=len(values),
        mean=float(values.mean()),
        std=float(np.sqrt(v)),
        amp_9_5=float(np.hypot(b[1], b[2])),
        share=float(1 - np.mean((values - x @ b) ** 2) / v) if v > 0 else None,
    )


def turning(data):
    signal = data["velocity"].numpy()[:, :, 2] - data["shaped"].numpy()[:, :, 2]
    shaped = data["shaped"].numpy()
    np.testing.assert_array_equal(shaped[:, -1], np.array(g2.RESERVED))
    t = np.arange(150) * TICK
    bank = [tone(t, y) for y in signal]
    return dict(
        **segments(signal, shaped),
        tone=bank,
        mean_amp_9_5=float(np.mean([d["amp_9_5"] for d in bank])),
        tone_fraction=float(
            sum(d["share"] * d["std"] ** 2 for d in bank)
            / sum(d["std"] ** 2 for d in bank)
        ),
    )


MODES = {"mean": [], "first3": [1, 2, 3], "fifth": [5], "first3_fifth": [1, 2, 3, 5]}


def arcs(load_archive, baseline):
    rows = []
    for i in range(1, 11):
        for wz in (0.18, -0.18, 0.36, -0.36, 0.0):
            cmd = (i / 10, 0.0, wz)
            path = f"v{i:02d}_w{wz:+.2f}.npz"
            d = load_archive(path)
            np.testing.assert_array_equal(d["t_ns"], np.arange(390) * 20_000_000)
            np.testing.assert_array_equal(d["command"][65:315], np.tile(cmd, (250, 1)))
            # Historical archives save pre-step velocity and post-shaping command.
            accepted = d["accepted"][65:315]
            rate = d["velocity"][66:316, 5]
            if cmd in g2.RESERVED:
                ix = g2.RESERVED.index(cmd)
                np.testing.assert_array_equal(
                    baseline["shaped"][ix].numpy(), accepted[:150]
                )
                np.testing.assert_array_equal(
                    baseline["velocity"][ix, :, 2].numpy(), rate[:150]
                )
            heading_rate = np.diff(d["yaw"][65:316]) / TICK
            entry = dict(name=path, speed=cmd[0], wz=wz)
            for name, sig in [("body", rate), ("heading", heading_rate)]:
                err = sig - accepted[:, 2]
                entry[name] = {k: forecast(err, hs) for k, hs in MODES.items()}
                entry[name]["rms_at_end"] = float(np.sqrt((err[150:] ** 2).mean()))
            rows.append(entry)
    return rows


def summarize(rows):
    def combine(model, key):
        return float(np.sqrt(np.mean([r[key][model]["test_mse"] for r in rows])))

    out = dict(n=len(rows))
    for k in ["body", "heading"]:
        rmse = {name: combine(name, k) for name in MODES}
        out[k] = dict(
            test_rmse=rmse,
            mean_amp_9_5=float(np.mean([r[k]["fifth"]["amp_9_5"] for r in rows])),
            improved=sum(
                r[k]["first3_fifth"]["test_mse"] < r[k]["first3"]["test_mse"]
                for r in rows
            ),
            delta_fraction=1 - (rmse["first3_fifth"] / rmse["first3"]) ** 2
            if rmse["first3"]
            else None,
        )
    return out


def recorded(load_archive, hashes):
    raw = real.checked(real.MEASURED, real.SHA)
    hashes[real.MEASURED.name] = real.SHA
    times = raw["imu_board_ns"]
    real.check_clock(times, "imu")
    traces = []
    old = ROOT.parents[2] / "task_p30w_core_v01/real/v01"
    meta = json.loads((old / "metrics.json").read_text())
    for pair, names in [("first", "D04-D05"), ("second", "D06-D07")]:
        path = old / f"{pair}.npz"
        hashes[path.name] = meta["pairs"][pair]["trace_sha256"]
        v = real.checked(path, hashes[path.name])
        sim = load_archive(names + ".npz")
        clock = v["board_ns"]
        np.testing.assert_array_equal(sim["t_ns"], clock - clock[0])
        np.testing.assert_array_equal(sim["command"], v["u"])
        prior = real.prior(times, clock)
        np.testing.assert_array_equal(times[prior], v["imu_ns"])
        np.testing.assert_array_equal(raw["imu"][prior], v["imu"])
        for which, (lo, hi) in zip(names.split("-"), v["edges_ns"], strict=True):
            lo += 10**9
            hi -= 10**9
            keep = (clock >= lo) & (clock < hi)
            original = (times >= lo) & (times < hi)
            ts = (clock[keep] - lo) * 1e-9
            t_native = (times[original] - lo) * 1e-9
            traces.append(
                dict(
                    name=which,
                    elapsed_s=float(hi - lo) * 1e-9,
                    max_sample_age_ms=float((clock - v["imu_ns"])[keep].max() * 1e-6),
                    native=tone(t_native, raw["imu"][original, 5]),
                    prior50=tone(ts, v["imu"][keep, 5]),
                    factory=tone(ts, v["factory_sim"][keep, 9]),
                    analytic=tone(ts, sim["velocity"][keep, 5]),
                )
            )
    return traces


def evaluate():
    verified_inputs()
    meta = json.loads((FINAL / "run.json").read_text())
    hashes = {
        "run.json": digest(FINAL / "run.json"),
        "temporal.py": digest(ROOT / "temporal.py"),
    }

    def load_archive(name):
        hashes[name] = meta["files"][name]
        return real.checked(FINAL / name, hashes[name])

    inputs = {}
    for name, folder in [
        ("analytic", g2.ROOT / "holdout"),
        ("g02", g2.ROOT / "holdout"),
        ("g03", REPLAY),
    ]:
        path = folder / (name + ".pt")
        hashes[path.name] = digest(path)
        inputs[name] = read(path)["data"]
    ensure(
        hashes["g03.pt"] == json.loads((REPLAY / "end.json").read_text())["sha256"],
        "G03 replay hash",
    )
    rows = arcs(load_archive, inputs["analytic"])
    cross = {}
    for low in (True, False):
        for mag in (0.18, 0.36, 0):
            group = [
                r for r in rows if (r["speed"] <= 0.4) == low and abs(r["wz"]) == mag
            ]
            tag = "low" if low else "high"
            cross[f"{tag}_{mag}"] = summarize(group)
    return dict(
        development={name: turning(data) for name, data in inputs.items()},
        historical=cross,
        archives=rows,
        recorded=recorded(load_archive, hashes),
        hashes=hashes,
    )


if __name__ == "__main__":
    result = evaluate()
    if sys.argv[1:] == ["--save-local"]:
        write(ROOT / "temporal.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
