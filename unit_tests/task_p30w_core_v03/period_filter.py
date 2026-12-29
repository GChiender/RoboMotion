"""Delay feedback ablation for constant-speed simulation only."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math
import sys
from core_v03.braking import Controller as Previous
from core_v03.controller import FORE, YAW_CAP, DT
from validation import HERE, write, read, digest, utc
import recheck

OUT = HERE / "development/filter01"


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
        self.buffer = Memory()

    def _clock_reset(self):
        super()._clock_reset()
        self.buffer = Memory()

    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)
        if legs and self.slow_mix:
            smooth = self.buffer.value(
                err, f * math.sqrt(abs(wz) / YAW_CAP), self.origin
            )
            u[:4, 0] += self.slow_mix * 0.205 * FORE * (err - smooth)
        else:
            self.buffer = Memory()


def trial(job):
    module = recheck.private("low_grid")
    module.slow_turn = type("Filter", (), {"Controller": Controller})
    return module.measure(job)


def grid():
    import low_grid as prior

    old = prior.verify(HERE / "development/slow01")
    controls = [r for r in old if r["model"] == "old"]
    OUT.mkdir(exist_ok=False)
    write(
        OUT / "run.json",
        dict(
            utc=utc(),
            code=digest(Path(__file__)),
            source=digest(HERE / "同相位反馈.md"),
            training_samples=0,
        ),
    )
    jobs = [(OUT, "new", r["w"], r["seconds"]) for r in controls]
    with ProcessPoolExecutor(10) as pool:
        rows = list(pool.map(trial, jobs))
    write(OUT / "scores.json", rows)
    write(
        OUT / "index.json",
        dict(end=utc(), files={p.name: digest(p) for p in OUT.iterdir()}),
    )
    prior.inspect(controls + rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        grid()
    else:
        print(len(read(OUT / "scores.json")))
