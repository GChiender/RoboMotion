"""One calibration pair only. Export periodic coefficients, not a time series."""

from signals import (
    recording,
    windows,
    dominant,
    coeff,
    equivalent,
    grid,
    need,
    digest,
    OLD,
)
from core_v01.controller import NAMES, DT
from core_v01.world import HERE
from pathlib import Path
import json
import numpy as np


def build():
    d = recording("first")
    out = dict(fit="D04-D05", source=digest(OLD / "first.npz"), harmonics=3)
    for (t, k), name, sign in zip(windows(d), ("left", "right"), (1, -1), strict=True):
        target = d["target"][k, :, :6]
        state = d["state"][k]
        need((sign * d["u"][k, 2] > 0).all(), "direction change")
        q = state[:, :12, 0]
        v = state[:, :12, 1]
        f = dominant(t, target[:, :12, 0])
        eq = equivalent(target[:, :12, :], q, v)
        values = np.c_[eq, grid(target)[:, 12:]]
        # Anchor to the first active 50 Hz command, not the asynchronous edge.
        tick = np.flatnonzero(sign * d["u"][:, 2] > 0)[0]
        elapsed = (d["board_ns"][k] - d["board_ns"][tick]) * 1e-9
        delay = json.loads((HERE / "plant.json").read_text())["effective_parameters"]
        lead = [DT / 2 + delay[n]["delay_ms"] * 1e-3 for n in NAMES]
        w = np.column_stack(
            [coeff(elapsed - dt, values[:, j], f) for j, dt in enumerate(lead)]
        )
        out[name] = dict(hz=f, coeff=w.tolist(), first_tick=int(tick), lead=lead)
    return out


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "Tools/p30w_motion/core_v03/wave.json"
    value = build()
    if path.exists():
        need(json.loads(path.read_text()) == value, "different calibration")
    else:
        with path.open("x") as f:
            json.dump(value, f, indent=2, allow_nan=False)
    print(digest(path))
