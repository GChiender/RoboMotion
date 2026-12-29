"""Simulation only. Discount a favorable preview only after it loses a terminal tick."""

from contextlib import contextmanager
from functools import lru_cache
from math import isfinite
from multiprocessing import get_start_method
from unittest.mock import patch
import release_bound as base
from release_bound import DT, LOW, BASE, check, suite

NAME = "fading"
FILES = (*base.FILES, "fading.py")


class Fading(base.Reserved):
    def criterion(self, sign, remaining, rate, forecast):
        flag = super().criterion(sign, remaining, rate, forecast)
        if self.area_veto:
            # A favorable forecast cannot meet the opposing-forecast test.
            # Both observations are available before the current command.
            falling = (
                self.older is not None
                and isfinite(self.older)
                and sign * (self.older - forecast) >= DT * LOW
            )
            self.proposed = self.area_veto = bool(falling)
            return self.area_veto
        return flag


@lru_cache(None)
def setup(name):
    if name != NAME:
        raise ValueError(name)
    return base.model("clock"), Fading


def report(job, d, p, info):
    check(isinstance(p, Fading) and job[0] == NAME, "wrong method")
    held = p.held is not None
    if held:
        check(
            p.proposed
            and p.held == p.off - 1
            and d["request"][p.held] == p.plan.sign * LOW,
            "invalid terminal interval",
        )
    return dict(
        **base.original.row(job, d, p, info),
        interior_steps=p.interior_steps,
        held_tick=int(held),
        proposed_tick=int(p.proposed),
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
