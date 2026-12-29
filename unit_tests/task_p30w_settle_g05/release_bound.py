"""Bound the early release caused by a favorable geometric preview. Offline simulation."""

from contextlib import contextmanager
from functools import lru_cache
from multiprocessing import get_start_method
from math import isfinite
from unittest.mock import patch
import sustained_suite as original
import queue_suite as suite
from pair_rule import model
from interior import variant
from angle_control import Approach
from core_v03.controller import DT, LOW
from review import BASE, check

NAME = "reserve"
FILES = (*original.FILES, "release_bound.py")


def limit(sign, remaining, rate, forecast):
    """Even one further tick would still leave the original gyro stopping horizon."""
    if (
        forecast is None
        or sign not in (-1, 1)
        or not all(map(isfinite, (remaining, rate, forecast)))
    ):
        return False
    v = sign * rate
    return bool(
        LOW <= v <= Approach.ceiling
        and sign * forecast > 0
        and sign * remaining > (1.5 + 1) * v * DT
    )


class Reserved(variant("midpoint")):
    area_veto = False

    def criterion(self, sign, remaining, rate, forecast):
        sustained = super().criterion(sign, remaining, rate, forecast)
        self.area_veto = limit(sign, remaining, rate, forecast)
        self.proposed = bool(self.proposed or self.area_veto)
        return sustained or self.area_veto


@lru_cache(None)
def setup(name):
    if name != NAME:
        raise ValueError(name)
    return model("clock"), Reserved


def report(job, d, p, info):
    check(isinstance(p, Reserved) and job[0] == NAME, "wrong method")
    held = p.held is not None
    if held:
        check(
            p.proposed
            and p.held == p.off - 1
            and d["request"][p.held] == p.plan.sign * LOW,
            "incorrect last command",
        )
    return dict(
        **original.row(job, d, p, info),
        interior_steps=p.interior_steps,
        proposed_tick=int(p.proposed),
        held_tick=int(held),
        area_veto=int(p.area_veto),
    )


@contextmanager
def activate():
    with (
        patch.object(suite, "FILES", FILES),
        patch.object(suite, "METHODS", (NAME,)),
        patch.object(suite, "setup", setup),
        patch.object(suite, "row", report),
    ):
        yield


def read(stage):
    a = suite.inspect(BASE / (NAME + "_" + stage), stage, NAME, FILES)
    for r in a:
        check(
            0
            <= int(r["area_veto"])
            <= int(r["held_tick"])
            <= int(r["proposed_tick"])
            <= 1,
            "invalid release proposal",
        )
    return a


if __name__ == "__main__":
    check(get_start_method() == "fork", "requires local Linux fork workers")
    with activate():
        raise SystemExit(int(bool(suite.main())))
