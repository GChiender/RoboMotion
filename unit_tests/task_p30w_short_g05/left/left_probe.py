"""Counterfactual left-origin restart probes. No device or training access."""

from copy import deepcopy
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from fixed_cases import schedule, warm, tl, ZERO
from restart_join import Join
from scan_join import finish, plan
from core_v03.controller import MID
from core_v03 import continuous, settling


class Left(Join):
    def __init__(self, name):
        self.label = name
        super().__init__("forecast")

    def reset(self):
        super().reset()
        self.guard_opt = set()
        self.count = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        pure = mode == "walk" and not any(command[:2]) and not any(self.velocity[:2])
        z = command[2] if pure else 0.0
        if not z:
            self.guard_opt = set()
        if (
            self.gap
            and self.previous_request > MID
            and abs(z) > MID
            and not self.quiet_frames
        ):
            if (
                z > 0
                and self.origin
                and abs(self.velocity[2]) <= MID
                or z < 0
                and not self.blend
            ):
                policy = self.label.split("/")
                self.guard_opt = set(policy[0 if z > 0 else -1].split("+"))
                f = self.guard_opt
                self.count += 1
                if "reset" in f or "clock" in f:
                    self._clock_reset()
                if "reset" in f or "pi" in f:
                    self.integral = 0.0
                if "reset" in f or "launch" in f:
                    self.blend = 0.0
                if "reset" in f or "brake" in f:
                    self.anchor, self.scale = 0.0, 1.0
                if "clear" in f or "reset" in f:
                    self._forget()
                if "linear" in f:
                    self.profile = "split"
                if "recover" in f:
                    self.anchor, self.scale = abs(z), 0.0
        f = self.guard_opt
        hold = self.decay[-1]
        if "hold" in f:
            self.decay[-1] = 0.0
        try:
            u = super().step(omega, gravity, q, dq, command, mode)
        finally:
            self.decay[-1] = hold
        for span, k, guard in [
            (slice(4), "hip", settling.hip_reference),
            (slice(4, 12), "pitch", continuous.project_calf),
        ]:
            if k in f:
                u[span, 0] = guard(u[span], q[span], dq[span])
        return u


def worker(job):
    label, (sh, mu, r, n, g, s, m) = job
    w = deepcopy(PREFIX[sh, mu, r, n, g])
    c = Left(label)
    for k, v in vars(w.controller).items():
        setattr(c, k, v)
    w.controller = c
    before, after, stand = schedule(sh, r, n, g, s, m)
    from baseline.short_history import observe

    res = (observe if DETAILS else finish)(w, after, stand)
    return dict(
        branch=label,
        shape=sh,
        mu=mu,
        w=r,
        n=n,
        pause=g,
        sign=s,
        m=m,
        active=c.count,
        **res,
    )


def run(path, mode, names):
    global PREFIX, DETAILS
    DETAILS = mode == "stress"
    if mode == "focus":
        keys = [("step", 0.9, 1.3, 150, g, s, 150) for g, s in ((12, 1), (24, -1))]
    elif mode == "near":
        keys = [
            ("step", 0.9, 1.3, 150, g, s, 150)
            for g, s in [(10, 1), (11, 1), (12, 1), *((i, -1) for i in range(24, 31))]
        ]
    elif mode == "stress":
        keys = [
            ("step", mu, 1.3, 150, g, s, 150)
            for mu in (0.9, 0.7, 0.5)
            for g, s in [(10, 1), (11, 1), (12, 1), *((i, -1) for i in range(24, 31))]
        ]
    elif mode == "all":
        keys = [
            k
            for m in ["short", "edges"]
            for k in plan(m)
            if k[2] > 0 and (m == "edges" or k[2] == 1.3)
        ]
    PREFIX = {}
    for sh, mu, r, n in sorted({k[:4] for k in keys}):
        seq, _, _ = schedule(sh, r, n, 0, 1, 150)
        w = warm("forecast", mu, seq)
        i = 0
        for g in sorted({k[4] for k in keys if k[:4] == (sh, mu, r, n)}):
            while i < g:
                w.step(ZERO)
                i += 1
            PREFIX[sh, mu, r, n, g] = deepcopy(w)
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(worker, product(names, keys)))
    tl.table(path, rows)
    for item in rows:
        if item["active"]:
            print(
                *(
                    round(item[k], 3) if isinstance(item[k], float) else item[k]
                    for k in [
                        "branch",
                        "pause",
                        "sign",
                        "clips",
                        "wheel_limit",
                        "tilt_deg",
                        "peak_xy_m",
                        "error",
                        "stopped",
                    ]
                )
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
