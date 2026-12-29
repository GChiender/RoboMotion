from brake_contact import BrakeContact
from copy import deepcopy
from check_grid import warm
from fixed_cases import schedule, ZERO, tl
from torque.substeps import trace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import sys
from core_v03.controller import DT, _smooth
from itertools import product


class Hip(BrakeContact):
    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if (
            self.active
            and self.in_brake
            and not self.ramped
            and not self.rested
            and self.age <= 1
        ):
            self.modify(u, omega, q, dq)
        return u

    def modify(self, u, omega, q, dq):
        scheme, location, time = self.label.split("_")
        window = 1 - _smooth(2 * self.age - 1)
        for i, sgn in [(2, 1.0)] if location == "rl" else [(2, 1.0), (1, -1.0)]:
            ref, kp, kd = u[i, 0], u[i, 3], u[i, 4]
            tau = kd / kp
            amp = DT / (DT + tau) if time == "damp" else 0.5 if time == "half" else 1.0
            if scheme == "oppose":
                err = sgn * max(0.0, sgn * (ref - q[i]))
            elif scheme == "vel":
                err = sgn * max(0.0, sgn * dq[i]) * tau
            elif scheme == "ref":
                err = sgn * max(0.0, sgn * (ref - self.prev[i]))
            elif scheme == "work":
                err = (
                    sgn
                    * max(0.0, sgn * (ref - q[i]))
                    * _smooth(sgn * dq[i] / abs(self.velocity[2]))
                )
            elif scheme == "match":
                err = sgn * max(
                    0.0,
                    sgn * (ref - q[i]) - tau * 0.3015 / 0.447 * abs(self.velocity[2]),
                )
            u[i, 0] -= window * amp * err
        self.prev[:] = u[:4, 0]


def one(task):
    label, g = task
    w = deepcopy(START[g])
    w.controller.__class__ = TRIAL
    w.controller.label = label
    w.controller.prev = w.mit[:4, 0].copy()
    a, b, c = schedule("step", -1.3, 150, g, 1, 150)
    base = dict(label=label, pause=g)
    try:
        status, d, raw = trace(w, b, len(b), c)
        f = raw["normal"]
        v = np.linalg.norm(d["last_vel"][:3])
        om = np.linalg.norm(d["last_vel"][3:6])
        angle = np.degrees(np.median(np.unwrap(d["yaw"])[-25:]) - d["yaw"][0])
        return dict(
            **base,
            state=status,
            good=int(status == "complete" and v < 0.03 and om < 0.06),
            clips=w.saturation.sum(),
            touch=np.sum(d["wheel_limit"])
            if "wheel_limit" in d
            else np.sum(np.abs(d["mit"][:, 12:, 1]) >= 15),
            early=f[:960, 2].max(),
            smooth=np.convolve(f[:960, 2], np.ones(40) / 40, mode="valid").max(),
            full=f[:, 2].max(),
            four=f.max(),
            early4=f[:960].max(),
            error=angle - np.degrees(DT * sum(b)),
            xy=np.linalg.norm(d["pos"][:, :2] - d["pos"][0, :2], axis=1).max(),
        )
    except ValueError as e:
        if "unexpected contact" not in str(e):
            raise
        return dict(**base, state="contact", good=0, clips=w.saturation.sum(), touch=1)


def run(cls, names, gaps=range(6, 14)):
    global START, TRIAL
    TRIAL = cls
    START = {}
    w = warm(0.9, schedule("step", -1.3, 150, 0, 1, 150)[0], BrakeContact)
    for g in range(1, max(gaps) + 1):
        w.step(ZERO)
        if g in gaps:
            START[g] = deepcopy(w)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rr = list(ex.map(one, product(names, gaps)))
    rr.sort(key=lambda r: -len(r))
    tl.table(Path(sys.argv[1]), rr)
    for label in names:
        rows = [v for v in rr if v["label"] == label]
        valid = [v for v in rows if v["good"]]
        print(
            label,
            len(valid),
            sum(v["clips"] for v in rows),
            sum(v["touch"] for v in rows),
            *[
                round(max(abs(v[k]) for v in valid), 3)
                for k in ["early", "smooth", "full", "four", "early4", "error", "xy"]
                if valid
            ],
        )


if __name__ == "__main__":
    run(
        Hip,
        [
            "_".join(a)
            for a in product(
                ["oppose", "vel", "ref", "work", "match"],
                ["rl", "diag"],
                ["damp", "full"],
            )
        ],
    )
