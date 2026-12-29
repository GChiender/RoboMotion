"""Independent, timestamp-preserving metrics for original D clips."""

import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from core_v01 import real
from core_v01.controller import NAMES

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "task_p30w_core_v01/real/v01"
BASE = HERE.parent / "task_p30w_core_v02/final"
PAIRS = {"first": "D04-D05", "second": "D06-D07"}
PK = np.repeat([415.0, 700.0, 700.0], 4)
DK = np.repeat([30.0, 17.0, 17.0], 4)


def need(y, key):
    if not y:
        raise ValueError(key)


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def check(d):
    need(tuple(d["axis_names"]) == NAMES, "axis order")
    t = d["board_ns"]
    need(np.all(np.diff(t) == 20_000_000), "clock")
    for key in ("imu", "target", "state"):
        src = d[key + "_ns"]
        need(
            np.all(np.diff(src) > 0)
            and np.all((src <= t) & (t - src <= real.MAX_MS[key] * 1e6)),
            "stale " + key,
        )
        need(np.isfinite(d[key]).all(), "non-finite")
    need(
        d["target"].shape == (len(t), 16, 7) and d["state"].shape == (len(t), 16, 8),
        "missing axes",
    )
    need(
        np.all(d["state"][:, :, 6] == 0) and np.all(d["state"][:, :, 5] == 4096),
        "motor error",
    )
    need(np.isfinite(d["u"]).all() and d["u"].shape == (len(t), 3), "command")


def recording(k):
    need(k in PAIRS, "pair")
    path = OLD / "metrics.json"
    need(
        digest(path)
        == "9cc230b0c4d16c8b7c7d59f9f779ce7d13f99a2370929c9e657f6ad20a136a4b",
        "input manifest",
    )
    d = real.checked(
        OLD / (k + ".npz"), json.loads(path.read_text())["pairs"][k]["trace_sha256"]
    )
    check(d)
    return d


def archive(name):
    path = BASE / "run.json"
    need(
        digest(path)
        == "8815faa9b2a276882eb7ad1dc720c294dbeb8066ffa829667a248e07f993e7df",
        "reference manifest",
    )
    return real.checked(BASE / name, json.loads(path.read_text())["files"][name])


def reference(k):
    return archive(PAIRS[k] + ".npz")


def dominant(t, y):
    need(
        y.shape == (len(t), 12)
        and len(t) > 30
        and np.isfinite(y).all()
        and np.all(np.diff(t) > 0),
        "sample",
    )
    need(np.ptp(y, axis=0).max() > 1e-12, "no cycle")
    grid, dt = np.linspace(t[0], t[-1], len(t), retstep=True)
    x = np.column_stack([np.interp(grid, t, w) for w in y.T])
    x = (x - x.mean(0)) * np.hanning(len(t))[:, None]
    nfft = 1 << int(np.ceil(np.log2(len(t) * 8)))
    spec = (abs(np.fft.rfft(x, nfft, axis=0)) ** 2).sum(1)
    i = 1 + spec[1:].argmax()
    need(i < len(spec) - 1, "nyquist")
    a, b, c = spec[i - 1 : i + 2]
    need(2 * b > a + c, "peak")
    return float((i + 0.5 * (c - a) / (2 * b - a - c)) / (dt * nfft))


def equivalent(target, q, v):
    need(
        target.shape == (*q.shape, 6) and v.shape == q.shape and q.shape[-1] == 12,
        "PD shape",
    )
    qp, vp, ff, kp, kd, limit = np.moveaxis(target, -1, 0)
    torque = ff + kp * (qp - q) + kd * (vp - v)
    return q + (np.clip(torque, -limit, limit) + DK * v) / PK


def design(t, f, n=3):
    phi = np.outer(t * f, np.arange(1, n + 1)) * 2 * np.pi
    return np.column_stack([np.ones(len(t)), np.cos(phi), np.sin(phi)])


def coeff(t, x, f, n=3):
    a = design(t, f, n)
    w, _, rank, _ = np.linalg.lstsq(a, x, rcond=None)
    need(rank == a.shape[1], "harmonic rank")
    return w


def phase_delta(t, x, y, fx, fy):
    def ph(z, f):
        c = coeff(t, z, f, 1)
        return c[1] - 1j * c[2]

    a, b = ph(x, fx), ph(y, fy)
    ok = (abs(a) > 1e-12) & (abs(b) > 1e-12)
    need(ok.sum() > 1, "no identifiable phase")
    diff = np.angle(b * a.conj())
    pair = np.subtract.outer(diff, diff)
    mask = np.triu(np.outer(ok, ok), 1)
    intra = np.degrees(np.angle(np.exp(1j * pair[mask])))
    return dict(
        absolute_deg=float(np.degrees(abs(diff[ok])).mean()),
        relative_deg=float(abs(intra).mean()),
        pairs=int(mask.sum()),
        phase_deg=np.degrees(diff).tolist(),
        actual_amp=abs(a).tolist(),
        sim_amp=abs(b).tolist(),
        identified=ok.tolist(),
    )


def windows(d):
    for lo, hi in d["edges_ns"]:
        k = (d["board_ns"] >= lo + 10**9) & (d["board_ns"] < hi - 10**9)
        t = (d["board_ns"][k] - lo) * 1e-9
        yield t, k


def grid(mit):
    return np.column_stack((mit[:, :12, 0], mit[:, 12:, 1]))


def scores(d, v):
    check(d)
    need(
        np.array_equal(v["command"], d["u"])
        and np.array_equal(v["t_ns"], d["board_ns"] - d["board_ns"][0])
        and tuple(v["axes"]) == NAMES,
        "inputs",
    )
    need(
        all(np.isfinite(v[k]).all() for k in ("mit", "q", "dq", "velocity", "base")),
        "finite",
    )
    ans = []
    for t, k in windows(d):
        actual = grid(d["state"][k])
        actual_cmd = grid(d["target"][k])
        state = np.column_stack((v["q"][k, :12], v["dq"][k, 12:]))
        cmd = grid(v["mit"][k])
        fx = dominant(t, actual[:, :12])
        fy = dominant(t, state[:, :12])
        phase = phase_delta(t, actual[:, :12], state[:, :12], fx, fy)
        cphase = phase_delta(
            t,
            actual_cmd[:, :12],
            cmd[:, :12],
            dominant(t, actual_cmd[:, :12]),
            dominant(t, cmd[:, :12]),
        )
        z = equivalent(
            d["target"][k, :12, :6], d["state"][k, :12, 0], d["state"][k, :12, 1]
        )
        emode = phase_delta(t, z, cmd[:, :12], dominant(t, z), dominant(t, cmd[:, :12]))
        e = state - actual
        e_cmd = cmd - actual_cmd
        rms = np.sqrt((e**2).mean(0))
        gerr = v["velocity"][k, 3:6] - d["imu"][k, 3:6]
        ans.append(
            dict(
                n=len(t),
                hz=fy,
                hz_real=fx,
                hz_diff=abs(fy - fx),
                phase=phase,
                cmd_phase=cphase,
                equivalent_phase=emode,
                wheel_mean=state[:, 12:].mean(0).tolist(),
                actual_wheel_mean=actual[:, 12:].mean(0).tolist(),
                yaw_real=float(d["imu"][k, 5].mean()),
                ripple_real=float(d["imu"][k, 5].std()),
                target_hz_real=dominant(t, actual_cmd[:, :12]),
                target_hz=dominant(t, cmd[:, :12]),
                axes=rms.tolist(),
                target_axes=np.sqrt((e_cmd**2).mean(0)).tolist(),
                cmd_mean=cmd.mean(0).tolist(),
                actual_cmd_mean=actual_cmd.mean(0).tolist(),
                wheel_mae_mean=float(abs(e_cmd[:, 12:].mean(0)).mean()),
                wheel_cmd_rmse=float(np.sqrt((e_cmd[:, 12:] ** 2).mean())),
                wheel_worst=float(max(rms[12:])),
                leg_worst=float(max(rms[:12])),
                wheel=float(np.sqrt((e[:, 12:] ** 2).mean())),
                leg=float(np.sqrt((e[:, :12] ** 2).mean())),
                rate_rmse=np.sqrt((gerr**2).mean(0)).tolist(),
                mean_yaw_bias=float(gerr[:, 2].mean()),
                mean_wz=float(v["velocity"][k, 5].mean()),
                ripple=float(v["velocity"][k, 5].std()),
            )
        )
    return ans


def summarize(d, v):
    windows = scores(d, v)
    z = np.column_stack([v["base"], v["velocity"][:, 3:], v["q"], v["dq"]])
    score = real.score(d, z)
    return dict(
        windows=windows,
        clips=int(v["saturation"][-1].sum()),
        peak_xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
        end_speed=float(np.linalg.norm(v["post_final_qvel"][:3])),
        end_rate=float(np.linalg.norm(v["post_final_qvel"][3:6])),
        **score,
    )
