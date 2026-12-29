"""Ablation of analytic terms under synthetic constant yaw, no learning and no real sensors."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from core_v01.__main__ import experiment, simulate
from core_v03.controller import TURNS, YAW_CAP, DT, FORE, BOTH, harmonics, rolling
from core_v03.braking import Controller
from signals import need, coeff, dominant, digest, HERE
from validation import write, table, utc, save, read
from native import rms

OUT = HERE / "development/rhythm01"
CONDITIONS = [
    "normal",
    "no_hip_p",
    "no_wheel_yaw",
    "no_odometry",
    "no_hip_i",
    "no_balance",
    "fixed_wave",
]


def amplitude(t, q, f):
    c = coeff(t, q, f * 0.5, 4)
    return np.sqrt(np.mean(c[1:5] ** 2 + c[5:] ** 2, axis=1)).tolist()


def repeat(t, q, period):
    need(
        period > 0 and np.all(np.diff(t) > 0) and t[-1] - t[0] > period,
        "insufficient time",
    )
    k = t >= t[0] + period
    shifted = np.column_stack([np.interp(t[k] - period, t, x) for x in q.T])
    return rms(shifted - q[k])


class Ablate(Controller):
    def __init__(self, drop):
        self.drop = drop
        super().__init__()

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        angle = self.slow_angle
        super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)
        if self.slow_mix != 1.0:
            return
        if self.drop in ("no_hip_p", "fixed_wave"):
            u[:4, 0] += 0.205 * FORE * err
        if self.drop in ("no_wheel_yaw", "fixed_wave"):
            w = BOTH[self.origin]
            u[12:, 1] = abs(wz) / YAW_CAP * (w[0, 12:] + harmonics(w, angle)[12:])

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        saved = self.integral
        if self.slow_mix == 1.0:
            if self.drop == "no_balance":
                return
            if self.drop in ("no_odometry", "fixed_wave"):
                freq = f * (1 + (np.sqrt(abs(wz) / YAW_CAP) - 1))
                self.drift = -DT * freq * rolling(omega, gravity, q, dq)
            if self.drop in ("no_hip_i", "fixed_wave"):
                self.integral = 0.0
        super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)
        self.integral = saved


def measure(v, w, hz):
    k = np.flatnonzero(v["label"] == "custom")[300:]
    need(len(k) == 600, "need 12 seconds after a six second run-in")
    t = np.arange(len(k)) * DT
    q = v["q"][k, :12]
    m = v["mit"][k, :12, 0]
    wheel = v["dq"][k, 12:]
    gyro = v["velocity"][k, 5:6]
    g = gyro[:, 0]
    a, b = amplitude(t, q, hz)[:2]
    stop = v["post_final_qvel"]
    return dict(
        hz=hz,
        measured=dominant(t, q),
        alternating=a,
        primary=b,
        command=dominant(t, m),
        q_deg_std=float(np.degrees(q.std(0).mean())),
        period=repeat(t, q, 1 / hz),
        twice=repeat(t, q, 2 / hz),
        speed=float(g.mean()),
        bias=float(g.mean() - w),
        ripple=float(g.std()),
        gyro_error=rms(g - w),
        xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
        peak_tilt=float(
            np.degrees(np.arccos(np.clip(-v["observation"][:, 5], -1, 1))).max()
        ),
        clips=int(v["saturation"][-1].sum()),
        speed_hits=int((abs(v["mit"][:, 12:, 1]) >= 15).sum()),
        stop_speed=float(np.linalg.norm(stop[:3])),
        stop_rate=float(np.linalg.norm(stop[3:6])),
        components={
            key: amplitude(t, z, hz)
            for key, z in {
                "q": q,
                "mit": m,
                "hip": q[:, :4],
                "thigh": q[:, 4:8],
                "calf": q[:, 8:12],
                "wheel": wheel,
                "gyro_z": gyro,
            }.items()
        },
    )


def trial(job):
    variant, w = job
    hz = TURNS[int(np.sign(w))][0] * np.sqrt(abs(w) / YAW_CAP)
    v = simulate(*experiment("custom", (0.0, 0.0, w), 18.0), controller=Ablate(variant))
    if variant == "normal":
        original = simulate(
            *experiment("custom", (0.0, 0.0, w), 18.0), controller=Controller()
        )
        for key in original:
            np.testing.assert_array_equal(v[key], original[key])
    return dict(variant=variant, w=w, **measure(v, w, hz)), v


def run():
    jobs = [(k, s * 0.18) for k in CONDITIONS for s in (1, -1)]
    OUT.mkdir(exist_ok=False)
    write(
        OUT / "run.json",
        dict(
            start=utc(),
            code=digest(Path(__file__)),
            plan=digest(HERE / "低速节律.md"),
            samples=0,
        ),
    )
    rows = []
    with ProcessPoolExecutor(8) as pool:
        for row, v in pool.map(trial, jobs):
            row["sha256"] = save(
                OUT / (str(row["variant"]) + "_" + str(row["w"]) + ".npz"), v
            )
            rows.append(row)
            print(
                row["variant"],
                row["w"],
                *[
                    round(row[k], 4)
                    for k in (
                        "measured",
                        "command",
                        "alternating",
                        "primary",
                        "period",
                        "twice",
                        "speed",
                        "ripple",
                        "xy",
                        "clips",
                    )
                ],
                flush=True,
            )
    write(OUT / "scores.json", rows)
    table(
        OUT / "低速消融.csv",
        [{k: v for k, v in d.items() if k != "components"} for d in rows],
    )
    write(
        OUT / "end.json",
        dict(end=utc(), n=len(rows), files={p.name: digest(p) for p in OUT.iterdir()}),
    )


def verify():
    pins = read(OUT / "run.json")
    need(
        pins["code"] == digest(Path(__file__))
        and pins["plan"] == digest(HERE / "低速节律.md"),
        "ablation source changed",
    )
    for name, sha in read(OUT / "end.json")["files"].items():
        need(digest(OUT / name) == sha, name)
    return len(read(OUT / "scores.json"))


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        run()
    else:
        print(verify())
