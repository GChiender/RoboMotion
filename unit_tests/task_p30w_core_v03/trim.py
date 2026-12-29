"""Identify leakage from two analytic responses on D04–D05. No optimization loop."""

import json
from pathlib import Path
import numpy as np
from core_v03.controller import Controller, TURNS, DT, YAW_CAP
from core_v01.__main__ import simulate
from core_v01.real import observed_initial
from signals import recording, windows, need, digest


def estimate(actual, held, one_cycle, f):
    a, b = np.array(held), np.array(one_cycle)
    need(
        np.isfinite([*a, *b, actual, f]).all() and abs(b[2] - a[2]) > 1e-8,
        "unidentified response",
    )
    alpha = np.clip((actual - a[2]) / (b[2] - a[2]), 0.0, 1.0)
    e, i, _ = a + alpha * (b - a)
    need(abs(i) > 1e-8 and e * DT / i > -1, "uninformative integral")
    return float(np.clip(np.log1p(e * DT / i) / DT, 0.0, f))


class Trace(Controller):
    def reset(self):
        super().reset()
        self.history = []

    def step(self, *args, **kwargs):
        u = super().step(*args, **kwargs)
        self.history.append(float(self.integral))
        return u


def calibrate():
    d = recording("first")
    steps = [("fit", "walk", u) for u in d["u"]]
    traces = {}
    for key in ("integral", "cycle"):
        ctl = Trace(key)
        v = simulate(steps, observed_initial(d), controller=ctl)
        need(not v["saturation"][-1].any(), "calibration saturation")
        traces[key] = np.c_[
            v["accepted"][:, 2] - v["observation"][:, 2],
            ctl.history,
            v["velocity"][:, 5],
        ]
    result = dict(
        fit="D04-D05",
        variables=["gyro_error_rad_s", "integral_rad", "simulated_wz_rad_s"],
    )
    for (name, sign), (_, mask) in zip(
        (("left", 1), ("right", -1)), windows(d), strict=True
    ):
        stable = np.flatnonzero(
            mask & np.isclose(d["u"][:, 2], sign * YAW_CAP, atol=1e-8, rtol=0)
        )
        need(len(stable) > 150 and np.all(np.diff(stable) == 1), "plateau")
        j = stable[round(1 / DT) :]
        act = float(d["imu"][j, 5].mean())
        samples = {k: t[j].mean(0).tolist() for k, t in traces.items()}
        result[name] = dict(
            ticks=[int(j[0]), int(j[-1])],
            actual=act,
            **samples,
            decay_per_s=estimate(act, *samples.values(), TURNS[sign][0]),
        )
    return result


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "Tools/p30w_motion/core_v03/trim.json"
    data = calibrate()
    if path.exists():
        need(json.loads(path.read_text()) == data, "calibration mismatch")
    else:
        with path.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
    print(digest(path), data["left"]["decay_per_s"], data["right"]["decay_per_s"])
