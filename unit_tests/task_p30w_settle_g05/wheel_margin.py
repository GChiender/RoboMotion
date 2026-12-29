"""Raw same-direction pressure test, with projection of the PI memory at full blend."""

from itertools import product
import sys
import numpy as np
from sensed_return import Sensed
from bilateral import grid_for, grid
from measure import ROOT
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


def clip_memory(nominal, slope, proportion, decayed):
    """Intersect four planned wheel inequalities with the segment [0,I] or [I,0]."""
    if (
        np.shape(nominal) != (4,)
        or np.shape(slope) != (4,)
        or not np.isfinite([*nominal, *slope, proportion, decayed]).all()
        or np.any(slope == 0)
    ):
        raise ValueError("unknown wheel allocation")
    # Reserve a few binary64 roundoff units for reconstructing the fast waveform.
    room = ROOM - 64 * np.spacing(ROOM)
    if np.max(abs(nominal + slope * (proportion + 1.8 * decayed))) <= room:
        return decayed
    a = ((-room - nominal) / slope - proportion) / 1.8
    b = ((room - nominal) / slope - proportion) / 1.8
    lo = max(np.minimum(a, b).max(), min(0.0, decayed))
    hi = min(np.maximum(a, b).min(), max(0.0, decayed))
    if lo > hi:
        raise ValueError("proportional turn exceeds wheel reserve")
    return min(hi, max(lo, decayed))


class Reserved(Sensed):
    def reset(self):
        super().reset()
        self.trims = 0
        self.max_removed = 0.0

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        k = min(_smooth((abs(wz) - MID) / (YAW_CAP - MID)) * self.turn_share, handover)
        if (
            k == 1.0
            and wheels
            and not vx
            and self.spin_mix == 1.0
            and not self.combined
        ):
            w = TURNS[self.origin][1]
            angle = (self.angle - DT * f) % 1.0
            base = w[0, 12:] + harmonics(w, angle)[12:]
            gain = -split(w) * SIDE * TRACK * ROLL
            factor = np.exp(-DT * self.decay[self.origin])
            nominal = self.integral * factor
            accepted = clip_memory(base, gain, 3 * err, nominal)
            if accepted != nominal:
                self.integral = accepted / factor
                self.trims += 1
                self.max_removed = max(self.max_removed, abs(accepted - nominal))
        # The original predictive and physical guards still run on every call.
        return super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)


def plans(name):
    if name == "nearby":
        return list(
            product(["step"], [0.9], [-1.3], range(184, 189), range(1, 15), [1], [150])
        )
    if name == "extra":
        return list(
            product(
                ["step"],
                [0.5, 0.7, 0.9],
                [-1.3, 1.3],
                [175, 183, 189, 199, 203, 211],
                [*range(1, 16), 30, 43, 44],
                [1],
                [150],
            )
        )
    return grid_for(name)


if __name__ == "__main__":
    grid.RawTurn = Reserved
    grid.inputs = plans
    grid.run(ROOT / sys.argv[1], sys.argv[3:], int(sys.argv[2]))
