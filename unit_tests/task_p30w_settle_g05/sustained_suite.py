"""Run the frozen two-observation release variant with the same physical and scoring code."""

from contextlib import contextmanager
from functools import lru_cache
from multiprocessing import get_start_method
from unittest.mock import patch
import queue_suite as suite
from pair_rule import model
from sustained_release import Sustained
from interior import variant
from stand_guard import row
from review import check, BASE
from core_v03.controller import LOW

NAME = "sustained"
FILES = (*suite.FILES, "sustained_release.py", "sustained_suite.py", "interior.py")


@lru_cache(None)
def setup(name):
    if name != NAME:
        raise ValueError(name)
    return model("clock"), variant("midpoint")


def measured_row(job, d, p, info):
    check(isinstance(p, Sustained) and job[0] == NAME, "wrong controller")
    held = p.held is not None
    if held:
        check(
            p.proposed
            and p.held == p.off - 1
            and d["request"][p.held] == p.plan.sign * LOW,
            "release shift",
        )
    return dict(
        **row(job, d, p, info),
        interior_steps=p.interior_steps,
        held_tick=int(held),
        proposed_tick=int(p.proposed),
    )


@contextmanager
def activate():
    # Retain a byte-for-byte copy of the previous benchmark code in situ.
    # This temporary binding is inherited by the local forked worker pool.
    with (
        patch.object(suite, "METHODS", (NAME,)),
        patch.object(suite, "FILES", FILES),
        patch.object(suite, "setup", setup),
        patch.object(suite, "row", measured_row),
    ):
        yield


def read(stage):
    a = suite.inspect(BASE / (NAME + "_" + stage), stage, NAME, FILES)
    for v in a:
        check(0 <= int(v["held_tick"]) <= int(v["proposed_tick"]) <= 1, "release flag")
    return a


if __name__ == "__main__":
    check(get_start_method() == "fork", "requires local Linux fork workers")
    with activate():
        raise SystemExit(int(bool(suite.main())))
