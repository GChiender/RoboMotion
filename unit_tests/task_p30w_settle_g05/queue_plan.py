"""Auditable three-window simulation groups with a reversal for each short turn."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
from itertools import product
from review import BASE, ROOT, check
from stand_batch import stage_keys, catalog
from queue_series import check_chunks, start, CHUNK
from queue_witness import CASES
from turning_back import CASES as DEVELOP, EXPERIMENTS
from delay_check import CONDITIONS

groups = ("focus", "short", "mirror", "dev", "stress", "new", "extra")


def extra_tests():
    return {**CASES, "wheel": DEVELOP[-2], "repeat": DEVELOP[-1]}


@lru_cache(None)
def _grid(tag):
    if tag not in groups:
        raise ValueError(tag)
    if tag == "mirror":
        items = [(label, (-1, *k[1:])) for label, k in _grid("short")]
        supplement = set(k for name in ("new", "extra") for _, k in _grid(name))
        check(
            supplement.isdisjoint(k for _, k in items),
            "overlap with supplemental group",
        )
    else:
        items = stage_keys(tag)
    if tag == "focus":
        keys = set(items)
        items += [
            k for k in product(CONDITIONS, extra_tests().values()) if k not in keys
        ]
    check(
        len(items) == len(set(items))
        and len(items)
        == dict(
            focus=352,
            short=2880,
            mirror=2880,
            dev=10079,
            stress=264,
            new=5120,
            extra=5120,
        )[tag],
        "incomplete list",
    )
    return tuple(items)


def inputs(tag):
    return list(_grid(tag))


def card(stage, name, files=()):
    if not files and name not in EXPERIMENTS:
        raise ValueError(name)
    selected = inputs(stage)
    c = catalog("short" if stage == "mirror" else stage, "bound")
    for f in (
        "queue_series.py",
        "queue_plan.py",
        "turning_back.py",
        "queue_witness.py",
        "pair_rule.py",
        "idle_imu.py",
        "queue_sites.py",
        "route_probe.py",
        *files,
    ):
        c["sources"][f] = sha256((ROOT / f).read_bytes()).hexdigest()
    c.update(
        stage=stage,
        size=len(selected),
        chunk=CHUNK,
        version=name,
        cases_sha=sha256(repr(selected).encode()).hexdigest(),
    )
    return c


def inspect(path, stage, name, files=()):
    start(path, card(stage, name, files), True)
    return check_chunks(path, inputs(stage), name)
