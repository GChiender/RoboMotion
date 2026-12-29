"""Sim-only. Plan the approach to the first angle. No new commands after release."""

from itertools import product
from functools import lru_cache
from math import isfinite, copysign, fsum
from unittest.mock import patch
import numpy as np
from core_v03.controller import DT, LOW, YAW_CAP
from reverse import brake_arc, SLEW, yaw_rate
from angle_control import Approach
from review import check, close
from pair_rule import model
from delay_check import CONDITIONS, delayed
from guard_review import ident
from queue_totals import checks
from stand_guard import row
import fading, full_imu, independent, return_damping as prior

MODES = ("horizon", "ramp")
STEP = SLEW * DT
CAP = Approach.ceiling


def inverse(left):
    """Largest initial rate of the discrete ramp which fits the remaining angle."""
    check(isfinite(left) and left >= 0, "invalid remaining angle")
    for i in range(1, 1 + int(np.ceil(CAP / STEP))):
        # On [(i-1)*STEP,i*STEP], the stopping ramp has i terms.
        if left <= DT * STEP * i * (i + 1) / 2:
            return min(CAP, left / (DT * i) + STEP * (i - 1) / 2)
    return CAP


def preview(mode, left, speed, last):
    check(
        mode in MODES
        and all(map(isfinite, (left, speed, last)))
        and left >= 0
        and LOW <= last <= CAP,
        "invalid preview",
    )
    desired = (
        inverse(left)
        if mode == "ramp"
        else (left - brake_arc(max(speed, 0.0))) / Approach.horizon
    )
    return max(LOW, min(CAP, float(desired), last + STEP))


class Valve(model("clock")):
    """Only a pre-waypoint, signed, one-tick limit. The raw request remains in the log."""

    def reset(self):
        super().reset()
        self.entry = None

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        entry, self.entry = self.entry, None
        if entry is not None:
            check(
                mode == "walk"
                and tuple(command[:2]) == (0.0, 0.0)
                and LOW <= abs(entry) <= CAP
                and entry * command[2] > 0
                and abs(entry) <= abs(command[2]) <= YAW_CAP,
                "pre-waypoint reference",
            )
            command = (0.0, 0.0, entry)
        return super().step(omega, gravity, q, dq, command, mode)


class Arrival(fading.Fading):
    method = "horizon"
    prior_rate = CAP

    def next(self, tick, omega, down, cancel=False):
        self.controller.entry = None
        cmd = super().next(tick, omega, down, cancel)
        if cmd and self.waypoint is None:
            sign = copysign(1.0, cmd)
            if abs(cmd) < LOW:
                return self._stop("invalid")
            v = preview(
                self.method,
                max(0.0, (self.first - self.integrated) * sign),
                yaw_rate(omega, down) * sign,
                self.prior_rate,
            )
            self.prior_rate = min(abs(cmd), v)
            self.controller.entry = sign * self.prior_rate
        return cmd


@lru_cache(None)
def route(name):
    check(name in MODES, "unknown approach")
    return type("AngleEntry", (Arrival,), dict(method=name))


def trial(job):
    name, (label, k) = job
    with (
        patch.object(full_imu, "Braked", Valve),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        d, p, info = full_imu.motion(k, tail=500, route=route(name))
    r = row((name, label, k), d, p, info)
    j, t = p.waypoint, p.start
    v = d["reference"][:j] * np.sign(k[2])
    check(
        np.all(v >= LOW - 1e-12)
        and np.all(v <= CAP + 1e-12)
        and np.all(np.diff(v) <= STEP + 1e-12)
        and t - j == k[4]
        and not d["reference"][j:t].any()
        and not d["reference"][p.off :].any(),
        "approach reference or zero interval",
    )
    close(
        [r["first_goal"], r["last_goal"]],
        np.degrees([k[2] * DT * k[3], k[2] * DT * k[5] * k[0]]),
        "wrong target",
    )
    return d, dict(
        **r,
        approach_steps=int(np.sum(v < CAP - 1e-9)),
        last_reference=float(v[-1]),
        entry_rate=float(d["gyro"][j, 2]),
        restart_rate=float(d["gyro"][t, 2]),
    )


@lru_cache(None)
def sample():
    a = set(prior.screen_keys())
    for stage in ("focus", "stress"):
        a.update(prior.inputs(stage))
    generic = {
        ("nominal", k)
        for k in product(
            (-1, 1), (0.5, 0.7, 0.9), (-1.3, 1.3), (150, 163), (1, 20, 45), (15, 50)
        )
    }
    check(generic <= prior.reference().keys() and len(generic) == 144, "unseen motions")
    return tuple(sorted(a | generic))


@lru_cache(None)
def grid():
    a = tuple(
        (label, k)
        for label in CONDITIONS
        for k in product(
            (-1, 1),
            (0.51, 0.62, 0.77, 0.89),
            (-1.3, 1.3),
            (147, 178),
            (1, 7, 18, 31, 44),
            (20, 45, 92, 160),
        )
    )
    earlier = {k for tag in (*prior.DEV, "new", "extra") for _, k in prior.inputs(tag)}
    check(
        len(set(a)) == len(a) == 5120 and earlier.isdisjoint(k for _, k in a),
        "reused conditions",
    )
    return a


def summary(rows):
    a = [checks(r) for r in rows]
    n = len(rows)

    def mean(f):
        return fsum(abs(float(r[f])) for r in rows) / n

    return dict(
        count=n,
        fails=sum(v["fail"] for v in a),
        pass1=sum(v["pass1"] for v in a),
        worst=max(v["all_angles"] for v in a),
        overspeed=sum(v["over"] for v in a),
        blocked=sum(v["blocked"] for v in a),
        unsettled=sum(v["unsettled"] for v in a),
        angle_fail=sum(v["angle_fail"] for v in a),
        peak=max(v["yaw_peak"] for v in a),
        wheel=max(v["wheel_max"] for v in a),
        load=max(v["all_peak"] for v in a),
        gap=mean("gap_turn"),
        relative=mean("relative_error"),
        final=mean("late_error"),
        duration=mean("first_s") + mean("active_s"),
        peak_xy=max(float(v["max_xy"]) for v in rows),
        lr20=max(float(r["cycle_rl_20n"]) for r in rows),
    )


def eligible(old, new):
    return (
        not new["fails"]
        and new["worst"] <= old["worst"]
        and new["pass1"] >= old["pass1"]
        and new["gap"] < old["gap"]
        and new["relative"] < old["relative"]
    )
