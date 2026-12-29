"""Bound the advance to the last braking horizon, with only the available IMU estimate."""

from itertools import product
from unittest.mock import patch
import sys
import numpy as np
import full_imu, independent
from heading_total import Approach
from reverse import brake_arc
from rate_preview import Ready, DT, YAW_CAP, CONDITIONS
from rest_damping import StandControl
from measure import tl
from review import BASE, check
from delay_check import delayed
from driver_witness import rates
from joint_guard import stage, run

window = brake_arc(YAW_CAP) + Approach.horizon * Approach.ceiling + DT * YAW_CAP


def final_window(target, estimate):
    left = np.sign(target) * (target - estimate)
    return bool(np.isfinite(left) and 0.0 <= left <= window)


class Gate(full_imu.FineRoute):
    def next(self, tick, omega, down, cancel=False):
        z = super().next(tick, omega, down, cancel)
        self.controller.imminent = bool(
            z
            and self.plan is not None
            and final_window(self.plan.target, self.plan.angle)
        )
        return z


class Local(Ready):
    def reset(self):
        super().reset()
        self.imminent = False

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if not self.imminent and not (command[2] and abs(command[2]) < self.ceiling):
            self.prior = None
        return super().step(omega, gravity, q, dq, command, mode)


class LocalMean(StandControl, Local):
    rule = "matched"


OPTIONS = {"local": LocalMean, "solo": Local}


def simulate(item):
    variant, label, k = item
    hdr = dict(version=variant, label=label)
    try:
        with (
            patch.object(full_imu, "Braked", OPTIONS[variant]),
            patch.object(independent, "World", delayed(independent.World, label)),
        ):
            d, p, info = full_imu.motion(k, route=Gate)
        a = full_imu.evaluate(k, d, p, info)
        return dict(
            **hdr,
            **{
                f: getattr(p.controller, f)
                for f in (
                    "bounded_bias",
                    "discarded",
                    "early",
                    "corrections",
                    "max_delta",
                    "intersected",
                )
            },
            late_w=max(abs(rates(d)[(p.off + 175) * 40 :])),
            **a,
        )
    except (ValueError, AssertionError, KeyError) as exc:
        return dict(
            **hdr, **dict(zip("sign mu r n g m".split(), k)), status=repr(exc), failed=1
        )


def jobs(stage_name, variants):
    return list(product(variants, CONDITIONS, stage(stage_name)))


if __name__ == "__main__":
    name, folder, workers, *variants = sys.argv[1:]
    run(BASE / folder, jobs(name, variants), int(workers), 120, simulate)
