"""V0.3.4 simulation. Single-clock, delayed hip feedback at steady low yaw."""

from collections import deque
import math
from ..braking import Controller as Previous
from ..controller import FORE, YAW_CAP, DT

__version__ = "0.3.4-sim"


class Memory:
    def __init__(self):
        self.f = None
        self.direction = None
        self.mix = 0.0
        self.data = deque()

    def value(self, err, f, direction):
        if (
            not math.isfinite(f)
            or not 0 < f < 0.5 / DT
            or direction not in (-1, 1)
            or not math.isfinite(err)
        ):
            raise ValueError("invalid cycle")
        if (self.f, self.direction) != (f, direction):
            self.data.clear()
            self.mix = 0.0
            self.f = f
            self.direction = direction
        lag = 1.0 / (DT * f)
        if lag > 3.0 / DT:
            self.data.clear()
            self.mix = 0.0
            return err
        n = math.floor(lag)
        frac = lag - n
        out = err
        if len(self.data) >= math.ceil(lag):
            old = self.data[-n]
            if frac:
                old += frac * (self.data[-n - 1] - old)
            self.mix = min(1.0, self.mix + 0.08)
            out += self.mix * 0.5 * (old - err)
        self.data.append(err)
        if len(self.data) > math.ceil(lag):
            self.data.popleft()
        return out


class Controller(Previous):
    def reset(self):
        super().reset()
        self.filtered = 0
        self.buffer = Memory()

    def _clock_reset(self):
        super()._clock_reset()
        self.buffer = Memory()

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)
        if (
            legs
            and self.slow_mix == 1.0
            and self.spin_mix == 1.0
            and wz == request
            and not vx
        ):
            smooth = self.buffer.value(
                err, f * math.sqrt(abs(wz) / YAW_CAP), self.origin
            )
            self.filtered += int(self.buffer.mix > 0.0)
            u[:4, 0] += self.slow_mix * 0.205 * FORE * (err - smooth)
        else:
            self.buffer = Memory()
