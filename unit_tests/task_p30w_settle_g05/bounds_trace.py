"""Preserve first failed allocation, without altering any control tick."""

from measure import ROOT, tl, rows
from review import BASE, key, RAW_KEY, check
from bilateral import diagnose
from sensed_return import Sensed
from core_v03.controller import (
    DT,
    MID,
    YAW_CAP,
    TURNS,
    SIDE,
    TRACK,
    ROLL,
    harmonics,
    split,
    _smooth,
)
from settle import ROOM
from concurrent.futures import ProcessPoolExecutor
import numpy as np, sys


def intervention():
    return [
        (
            r["shape"],
            float(r["mu"]),
            float(r["r"]),
            int(r["n"]),
            int(r["pause"]),
            1,
            int(r["m"]),
        )
        for r in rows(BASE / "sensed_blind/unused.csv")
        if r["status"] != "ok"
    ]


def probe(k):
    data = {}

    class Witness(Sensed):
        def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
            spin = self.turn_share
            try:
                return super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)
            except ValueError:
                gain = min(_smooth((abs(wz) - MID) / (YAW_CAP - MID)) * spin, handover)
                w = TURNS[self.origin][1]
                theta = (self.angle - DT * f) % 1.0
                open_loop = w[0, 12:] + harmonics(w, theta)[12:]
                pi = self.integral * np.exp(
                    -DT * self.decay[self.origin] * gain * self.spin_mix
                )
                fb = 3 * err + 1.8 * pi
                slope = -split(w) * SIDE * TRACK * ROLL
                predicted = u[12:, 1] + gain * (open_loop + slope * fb - u[12:, 1])
                axis = abs(predicted).argmax()
                data.update(
                    gain=gain,
                    phase=theta,
                    accepted=wz,
                    gyro=wz - err,
                    pi=pi,
                    prop=3 * err,
                    feedback=fb,
                    axis=["FL", "FR", "RL", "RR"][axis],
                    target=predicted[axis],
                    reserve=ROOM - abs(predicted[axis]),
                    base=open_loop[axis],
                    slope=slope[axis],
                )
                raise

    r = diagnose((Witness, k, None))
    check(
        r["exception"] == "ValueError('no wheel margin')" and data,
        "expected allocation guard",
    )
    return {**r, **data}


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        info = list(ex.map(probe, intervention()))
    tl.table(ROOT / sys.argv[1], info)
    for r in info:
        print(
            *[
                r[k]
                for k in (
                    "g",
                    "end_ms",
                    "gain",
                    "accepted",
                    "gyro",
                    "pi",
                    "prop",
                    "feedback",
                    "axis",
                    "target",
                    "reserve",
                    "base",
                    "slope",
                )
            ]
        )
