"""Development only. Test reducing an existing damping channel during stand recovery."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import copysign, radians, isfinite
from pathlib import Path
from statistics import fmean
from unittest.mock import patch
import numpy as np
from angle_control import Approach
from core_v03.controller import DT, SIDE, TRACK, ROLL
from delay_check import CONDITIONS, delayed
from reverse import yaw_rate
from settle import ROOM
from guard_review import detail, ident
from joint_guard import data
from queue_audit import partition
from queue_plan import inputs
from queue_totals import checks
from measure import tl
from review import check, BASE, rows
from pair_rule import model, value
from stand_guard import row
import fading, full_imu, independent

DEV = ("focus", "short", "mirror", "dev", "stress")
names = {"return05": 0.5, "return10": 1.0}
FOLDER = BASE / "return_damping_v2"
FIELDS = "short_error error late_error cycle_wz cycle_psi_dot pre_peak final_peak late_peak late_pre cycle_rl_20n cycle_rl_n cycle_all_n max_xy tail_xy_max late_last_ms".split()
PREFIX = "initial_mit request_sha prior_sha packet_hash release_deg first_error target_deg active_s first_s frames gap_turn".split()


def shrink(w, offset, band):
    check(
        band in names.values() and isfinite(w) and isfinite(offset), "bad observation"
    )
    if w * offset >= 0:
        return w
    drop = max(0.0, abs(offset) - radians(band)) / Approach.horizon
    return copysign(max(0.0, abs(w) - drop), w)


def accumulator(prev, s, now, active):
    if not active:
        return None, 0.0
    check(
        isfinite(now) and isfinite(s) and (prev is None or isfinite(prev)), "bad gyro"
    )
    return now, 0.0 if prev is None else s + (now + prev) * 0.5 * DT


class Returning(model("clock")):
    def reset(self):
        super().reset()
        self.stand_last_rate = None
        self.stand_excursion = 0.0
        self.stand_trim_count = 0
        self.stand_trim_peak = 0.0
        self.stand_motion_peak = 0.0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        prev = self.previous_w
        updates = self.active_updates
        u = super().step(omega, gravity, q, dq, command, mode)
        active = mode == "stand" and not any(command) and bool(self.weight)
        rate = yaw_rate(omega, gravity)
        self.stand_last_rate, self.stand_excursion = accumulator(
            self.stand_last_rate, self.stand_excursion, rate, active
        )
        self.stand_motion_peak = max(self.stand_motion_peak, abs(self.stand_excursion))
        if not active or prev is None or self.stand_excursion * rate >= 0:
            return u
        w = value(prev, omega[2], "clock")
        v = shrink(w, self.stand_excursion, self.band)
        if w == v or (w != omega[2] and self.active_updates == updates):
            return u
        x = u[12:, 1]
        y = x + SIDE * TRACK * ROLL * (v - w) * 6.0 * self.weight
        if max(abs(x)) < ROOM - 1.0e-9 and max(abs(y)) <= ROOM:
            check(
                v * w >= 0 and abs(v) <= abs(w) and w * omega[2] > 0,
                "changed damping direction",
            )
            self.stand_trim_peak = max(self.stand_trim_peak, float(max(abs(y - x))))
            self.stand_trim_count += 1
            x[:] = y
        return u


@lru_cache(None)
def cls(name):
    return type("ReturnCheck", (Returning,), dict(band=names[name]))


@lru_cache(None)
def reference():
    a, _ = partition({k: data(BASE / ("fading_" + k)) for k in DEV})
    check(len(a) == 16126, "incomplete development")
    return detail(a)


@lru_cache(None)
def screen_keys():
    d = reference()
    sel = {k for k, r in d.items() if abs(float(r["late_error"])) > 1.5}
    check(len(sel) == 156, "selection changed")
    for tag in CONDITIONS:
        h = sorted(k for k in d if k[0] == tag)
        for f in FIELDS:
            sel.add(max(h, key=lambda x: abs(float(d[x][f]))))
    return tuple(sorted(sel))


@lru_cache(None)
def fresh_keys():
    h = tuple(
        (label, k)
        for label in CONDITIONS
        for k in product(
            (-1, 1),
            (0.53, 0.64, 0.76, 0.86),
            (-1.3, 1.3),
            (149, 182),
            (1, 2, 6, 22, 42),
            (17, 51, 96, 180),
        )
    )
    check(len(h) == len(set(h)) == 5120, "wrong size")
    earlier = {k for tag in (*DEV, "new", "extra") for _, k in inputs(tag)}
    check(earlier.isdisjoint(k for _, k in h), "overlapping condition")
    return h


def trial(job):
    name, key = job
    label, k = key
    ref = reference()[key]
    with (
        patch.object(full_imu, "Braked", cls(name)),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        d, p, info = full_imu.motion(k, tail=500, route=fading.Fading)
    r = row((name, label, k), d, p, info)
    c = p.controller
    check(all(str(r[x]) == ref[x] for x in PREFIX), "different motion before release")
    if c.stand_trim_count == 0:
        check(r["final_mit"] == ref["final_mit"], "unexplained command")
    return dict(
        **r,
        less=c.stand_trim_count,
        peak_trim=c.stand_trim_peak,
        peak_motion=c.stand_motion_peak,
        unchanged_prefix=1,
    )


def eligible(old, new):
    return bool(
        not new["fails"]
        and new["max"] < old["max"]
        and new["mae"] < old["mae"]
        and new["pass1"] >= old["pass1"]
    )


def choice(old, versions):
    check(set(versions) == set(names), "missing candidate")
    allowed = [k for k, v in versions.items() if eligible(old, v)]
    return (
        min(allowed, key=lambda k: (versions[k]["max"], -names[k])) if allowed else None
    )


def stats(d):
    a = [checks(r) for r in d]
    return dict(
        count=len(d),
        fails=sum(v["fail"] for v in a),
        max=max(v["worst"] for v in a),
        mae=fmean(v["worst"] for v in a),
        pass1=sum(v["pass1"] for v in a),
        lr20_n=max(float(v["cycle_rl_20n"]) for v in d),
        wheel_n=max(v["all_peak"] for v in a),
        peak_xy=max(float(r["max_xy"]) for r in d),
        changed=sum(int(v.get("less", 0)) > 0 for v in d),
    )


def identity():
    return sha256(
        Path(__file__).read_bytes()
        + repr((screen_keys(), names)).encode()
        + b"".join(
            sha256((Path(__file__).parent / k).read_bytes()).digest()
            for k in fading.FILES
        )
    ).hexdigest()


def review():
    check((FOLDER / "inputs.txt").read_text() == identity(), "source changed")
    d = reference()
    a = screen_keys()
    current = stats([d[k] for k in a])
    result = {}
    for name in names:
        h = data(FOLDER / name)
        check(set(detail(h)) == set(a), "different keys")
        for r in h:
            base = d[ident(r)]
            check(
                r["version"] == name
                and all(base[x] == r[x] for x in PREFIX)
                and int(r["unchanged_prefix"]),
                "changed prefix",
            )
            check(
                0 <= int(r["less"]) <= 500
                and (r["final_mit"] != base["final_mit"]) == bool(int(r["less"])),
                "intervention",
            )
        result[name] = stats(h)
    return dict(
        original=current,
        variants=result,
        decision=choice(current, result),
        fresh=len(fresh_keys()),
    )


def simulate(workers, resume):
    keys = screen_keys()
    FOLDER.mkdir(exist_ok=resume)
    stamp = FOLDER / "inputs.txt"
    if not resume:
        with stamp.open("x") as f:
            f.write(identity())
    check(stamp.read_text() == identity(), "different experiment")
    with ProcessPoolExecutor(workers) as pool:
        for name in names:
            root = FOLDER / name
            root.mkdir(exist_ok=resume)
            for start in range(0, len(keys), 24):
                part = keys[start : start + 24]
                f = root / f"data_{start:06d}.csv"
                if not f.exists():
                    a = list(pool.map(trial, [(name, k) for k in part]))
                    tmp = f.with_suffix(".part")
                    tl.table(tmp, a)
                    check(
                        set(detail(rows(tmp))) == set(part) and not f.exists(),
                        "bad chunk",
                    )
                    tmp.rename(f)
                print(name, start + len(part), "of", len(keys), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--workers", type=int, choices=range(1, 31))
    p.add_argument("--resume", action="store_true")
    opt = p.parse_args()
    if opt.workers:
        simulate(opt.workers, opt.resume)
    print(json.dumps(review(), allow_nan=False))
