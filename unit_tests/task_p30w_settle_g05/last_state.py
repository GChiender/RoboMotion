"""Reproduce the wheel and hip state on both sides of the last active control tick."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
import numpy as np
import full_imu, independent
from core_v03.controller import Q_STAND, FORE, SIDE, ROLL, TRACK
from review import BASE, rows, check, close
from guard_review import ident, detail
from queue_suite import compare_run
from last_window import Gate
from delay_check import CONDITIONS, delayed
from stand_guard import row
from pair_rule import model
from turning_back import CASES
from measure import tl
from reverse import yaw_rate


def features(q, dq):
    return (
        float(FORE @ (q[:4] - Q_STAND[:4]) * 0.447 / (4 * 0.3015)),
        float(FORE @ dq[:4] * 0.447 / (4 * 0.3015)),
    )


class Capture(model("clock")):
    def reset(self):
        super().reset()
        self.joint_log = []
        self.decisions = []

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        previous = self.hip_forecast
        u = super().step(omega, gravity, q, dq, command, mode)
        self.joint_log.append((q.copy(), dq.copy(), previous, self.hip_forecast))
        return u


class Decision(Gate):
    def next(self, t, omega, gravity, cancel=False):
        r = super().next(t, omega, gravity, cancel)
        self.controller.decisions.append(self.integrated)
        return r


def observe(item):
    label, k = item
    with (
        patch.object(full_imu, "Braked", Capture),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        d, p, info = full_imu.motion(k, tail=500, route=Decision)
    a = row(("both", label, k), d, p, info)
    t = p.off
    log = p.controller.joint_log[-len(d["yaw"]) :]
    imu = np.degrees(p.controller.decisions) - a["target_deg"]
    check(len(imu) == t + 1 and t > 30, "release")
    yaw = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0])) - a["target_deg"]
    detail = []
    for j in range(t - 30, t + 500):
        q, dq, forecast, new = log[j]
        h, v = features(q, dq)
        u = d["mit"][j]
        ref, _ = features(u[:, 0], dq)
        rate = yaw_rate(d["gyro"][j], d["down"][j])
        force = d["normal"][40 * j : 40 * (j + 1)]
        active = (u[:, 0] - q) * u[:, 3] + (u[:, 1] - dq) * u[:, 4] + u[:, 2]
        detail.append(
            dict(
                label=label,
                **dict(zip("sign mu r n g m".split(), k)),
                tick=j - t,
                request=d["request"][j],
                accepted=d["accepted"][j],
                gyro=d["gyro"][j, 2],
                omega=rate,
                imu_error=imu[j] if j <= t else "",
                yaw_error=yaw[j],
                hip_prior=np.degrees(forecast),
                hip_next=np.degrees(new),
                hip=np.degrees(h),
                hip_dq=np.degrees(v),
                hip_mit=np.degrees(ref),
                torque=float(FORE @ active[:4] / 4),
                wheel=float(-SIDE @ dq[12:] / 4 / (TRACK * ROLL)),
                wheel_target=float(-SIDE @ u[12:, 1] / 4 / (TRACK * ROLL)),
                **{k: np.mean(v) for k, v in zip(("fl", "fr", "rl", "rr"), force.T)},
            )
        )
    return a, detail


def verify(episodes, samples):
    ref = detail([r for r in rows(BASE / "turning_back.csv") if r["version"] == "both"])
    check(len(episodes) == 48 and len(samples) == 48 * 530, "coverage")
    for i, r in enumerate(episodes):
        compare_run(r, ref[ident(r)])
        b = samples[i * 530 : (i + 1) * 530]
        check(
            all(
                ident(z) == ident(r) and int(z["tick"]) == n - 30
                for n, z in enumerate(b)
            ),
            "sequence",
        )
        close(
            [float(b[30]["imu_error"]), float(b[30]["yaw_error"])],
            [
                float(r[n]) - float(r["target_deg"])
                for n in ("imu_release", "release_deg")
            ],
            "reference",
        )
        close(
            [
                np.median([float(z["yaw_error"]) for z in b[j - 25 : j]])
                for j in (105, 230, 530)
            ],
            [float(r[k]) for k in ("short_error", "error", "late_error")],
            "trajectory",
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(observe, product(CONDITIONS, CASES)))
    path = BASE / "last_state"
    path.mkdir(exist_ok=False)
    tl.table(path / "episodes.csv", [r[0] for r in results])
    tl.table(path / "samples.csv", [z for r in results for z in r[1]])
    verify(rows(path / "episodes.csv"), rows(path / "samples.csv"))
    print("48 x 530 controller samples")
