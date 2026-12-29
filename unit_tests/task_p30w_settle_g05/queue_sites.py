"""Replay the same 8 control inputs at the start position of all 34 layouts."""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
from collections import Counter
import full_imu, independent
from delay_check import delayed
from independent import scenes
from pair_rule import model as pair
from stand_guard import row, problems, Bounded
from last_window import Gate
from route_probe import CASES as PRIOR
from queue_witness import CASES
from guard_review import detail, ident
from review import BASE, check, rows, finite
from joint_guard import data
from measure import tl
from heading_repeat import verify_row

TRIALS = {
    "opposite": ("all_4ms", CASES["opposite"]),
    "right": ("hip_late", CASES["right"]),
    "left": ("nominal", CASES["left"]),
    "touch": ("nominal", CASES["touch"]),
    "settle": ("all_4ms", CASES["settle"]),
    "neighbor": ("hip_late", CASES["neighbor"]),
    "continue40": ("nominal", PRIOR[0]),
    "reverse20": ("nominal", PRIOR[4]),
}


def model(name):
    return Bounded if name == "bound" else pair(name)


def jobs(name):
    model(name)
    a = sorted(scenes.layouts())
    check(len(a) == 34 and len(set(TRIALS.values())) == 8, "layouts")
    return list(product([name], a, TRIALS))


def one(item):
    name, site, tag = item
    label, k = TRIALS[tag]
    with (
        patch.object(full_imu, "Braked", model(name)),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        d, p, info = full_imu.motion(k, site=site, tail=500, route=Gate)
    return dict(
        site=site,
        example=tag,
        geometry_pass=int(not info["hit"] and info["clearance_m"] > 0.0),
        **row((name, label, k), d, p, info),
    )


def compare(r, ref):
    check(ident(r) == TRIALS[r["example"]], "wrong motion")
    problems(r)
    c = finite(r, "clearance_m")[0]
    check(int(r["geometry_pass"]) == int(not r["hit"] and c > 0.0), "geometry status")
    if int(r["geometry_pass"]):
        verify_row(ref, {name: r[name] for name in ref})


def check_grid(a, name):
    keys = {(r["version"], r["site"], r["example"]) for r in a}
    check(len(keys) == len(a) and keys == set(jobs(name)), "layout coverage")
    reference = detail(data(BASE / (name + "_focus")))
    for r in a:
        compare(r, reference[ident(r)])
    return dict(
        count=len(a),
        layouts=len({r["site"] for r in a}),
        mit_unique=len({r["final_mit"] for r in a}),
        clearance_m=min(float(r["clearance_m"]) for r in a),
        worst_error=max(abs(float(r["late_error"])) for r in a),
        failed=sum(not int(r["geometry_pass"]) or int(r["extended_failed"]) for r in a),
    )


if __name__ == "__main__":
    name = sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        a = list(pool.map(one, jobs(name)))
    f = BASE / (name + "_sites.csv")
    tl.table(f, a)
    print(check_grid(rows(f), name))
