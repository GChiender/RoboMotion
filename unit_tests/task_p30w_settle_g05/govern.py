"""Pure-spin braking with an observation-only velocity preview. MuJoCo use only."""

from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
import numpy as np
from core_v03.controller import FORE, DT, YAW_CAP, BOTH, ROLL, TRACK, _smooth
from core_v03.settling import hip_reference
from settle import ROOM
from reverse import SLEW, DELAY, WHEEL_LIMIT, yaw_rate
from heading_total import Braked
from review import BASE
from full_imu import evaluate
import full_imu
from measure import tl
from servo_preview import grid, position_change
from driver_witness import CONDITIONS, trace
from driver_balance import TOUCH

actual_hip_delay = 0.004 + 0.004
LOOK = 2 * DT + DELAY + actual_hip_delay
STEP = SLEW * DT


def anticipate(direction, previous, current, cap):
    if previous is None or not direction:
        return 0.0
    v = direction * current
    speedup = direction * (current - previous)
    peak = np.where((v > 0) & (speedup > 0), v + (LOOK / DT) * speedup, 0.0)
    return float(direction * min(cap, max(0.0, max(peak) - YAW_CAP)))


def budget(rate, step, old):
    return float(np.sign(rate) * min(abs(rate), step + max(0.0, np.sign(rate) * old)))


def common(before, loss, bias):
    if (
        not np.isfinite([loss, bias]).all()
        or before.shape != (4,)
        or not np.isfinite(before).all()
        or max(abs(before)) >= WHEEL_LIMIT
    ):
        raise ValueError("invalid wheel inputs")
    # Same two floating-point operations as the nominal path when feasible.
    raw = (before + loss) - bias
    if np.max(abs(raw)) < WHEEL_LIMIT:
        return raw, 0.0
    offset = loss - bias
    room = max(0.0, ROOM - max(np.sign(offset) * before))
    actual = np.sign(offset) * min(abs(offset), room)
    return before + actual, abs(actual - offset)


class Common(Braked):
    def reset(self):
        super().reset()
        self.bounded_bias = 0
        self.discarded = 0.0

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        if not (
            self.slow_mix
            and self.spin_mix == 1.0
            and not self.combined
            and self.comp != "off"
        ):
            return super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)
        before = u[12:, 1].copy()
        # Ask the original balance stage for the scalar bias alone. No wheel
        # is allowed to reach its hard stop before the common update is chosen.
        u[12:, 1] = 0.0
        super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)
        self.pre = before.copy()
        stride = np.sqrt(abs(wz) / YAW_CAP)
        active = blend * _smooth(abs(wz) / 0.15)
        low = BOTH[self.origin]
        loss = (
            0.072
            - 0.015 * _smooth(1 - stride * stride)
            - stride * stride * np.mean(low[0, 12:]) / ROLL
        )
        part = active * self.slow_mix * loss * ROLL
        bias = active * self.drift[0] * ROLL
        if np.max(abs(u[12:, 1] - (part - bias))) > 1.0e-10:
            raise ValueError("common contribution no longer matches reference")
        final, unused = common(before, part, bias)
        u[12:, 1] = final
        if unused:
            self.bounded_bias += 1
            self.discarded = max(self.discarded, unused)


class Forecast(Common):
    cap = 2 * STEP
    ramp = False

    def reset(self):
        super().reset()
        self.prior = None
        self.previous_delta = 0.0
        self.corrections = 0
        self.max_delta = 0.0
        self.intersected = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        current = np.array([omega[2], yaw_rate(omega, gravity)])
        rate = 0.0
        if self.braking and mode == "walk" and command[2]:
            rate = anticipate(np.sign(command[2]), self.prior, current, self.cap)
            if self.ramp:
                rate = budget(rate, STEP, self.previous_delta)
            if rate:
                old = u[:4, 0].copy()
                u[:4, 0] += position_change(rate, u[:4, 3], u[:4, 4])
                safe = hip_reference(u[:4], q[:4], dq[:4])
                self.intersected += int(not np.array_equal(u[:4, 0], safe))
                u[:4, 0] = safe
                self.corrections += 1
                self.max_delta = max(self.max_delta, float(max(abs(safe - old))))
        self.prior = current
        self.previous_delta = rate
        return u


class Ramp(Forecast):
    ramp = True


class One(Forecast):
    cap = STEP


OPTIONS = {"one": One, "two": Forecast, "ramp": Ramp, "bias": Common, "old": Braked}


def summarize(k, a):
    print(
        k,
        len(a),
        sum(r["failed"] for r in a),
        *(
            round(max((abs(r[f]) for r in a if f in r), default=-1), 6)
            for f in "cycle_psi_dot error short_error max_delta intersected bounded_bias discarded final_peak".split()
        ),
        flush=True,
    )


def run_one(job):
    who, label, k = job
    fixed = dict(feedback=who, label=label)
    try:
        with patch.object(full_imu, "Braked", OPTIONS[who]):
            d, p, info = trace(k, label)
        a = evaluate(k, d, p, info)
        return dict(
            **fixed,
            **{
                f: getattr(p.controller, f, 0)
                for f in (
                    "corrections",
                    "max_delta",
                    "intersected",
                    "bounded_bias",
                    "discarded",
                )
            },
            **a,
        )
    except (KeyError, ValueError, AssertionError) as exc:
        return dict(
            **fixed,
            **dict(zip("sign mu r n g m".split(), k)),
            failed=1,
            status=repr(exc),
        )


def batch(folder, items, workers):
    with ProcessPoolExecutor(workers) as pool:
        a = list(pool.map(run_one, items))
    tl.table(folder, sorted(a, key=lambda r: -len(r)))
    for who in sorted(set(r["feedback"] for r in a)):
        summarize(who, [r for r in a if r["feedback"] == who])


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "test":
        batch(
            BASE / "govern-test.csv",
            product(
                ["two", "one", "ramp"],
                CONDITIONS,
                [TOUCH, *[k for k in grid() if k[2] > 0 and k[3] == 178]],
            ),
            12,
        )
    elif name == "all":
        batch(BASE / "govern-all.csv", product(sys.argv[2:], CONDITIONS, grid()), 15)
    else:
        raise ValueError(name)
