"""Counterfactual timing and layout checks, with nominal command manifests unchanged."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
import sys
import numpy as np
import independent
from independent import scenes
from delay_check import CONDITIONS, delayed
from net_review import ID, coherent, sections
from net_stop import StopRoute
from route_probe import motion, CASES
from review import ROOT, BASE, check, rows, key, select, close
from measure import tl
from heading_total import success, score


def jobs(name):
    if name == "site":
        return list(product(sorted(scenes.layouts()), [CASES[0], CASES[4]]))
    if name == "driver":
        return list(product(CONDITIONS, CASES))
    raise KeyError(name)


def validate(r):
    coherent(r)
    check(
        not r["hit"] and (r["clearance_m"] == "" or float(r["clearance_m"]) >= 0),
        "unexpected environment",
    )
    if r["clearance_m"] != "":
        check(np.isfinite(float(r["clearance_m"])), "invalid geometry")


def apply(item):
    label, k = item
    is_time = label in CONDITIONS
    seed = dict(label=label, **dict(zip(ID.split(), k, strict=True)))
    cls = delayed(independent.World, label) if is_time else independent.World
    try:
        with patch.object(independent, "World", cls):
            d, a, info = motion(
                k, StopRoute, tail=200, layout=None if is_time else label
            )
        info.setdefault("hit", "")
        info.setdefault("clearance_m", "")
        summary = dict(
            **seed,
            status=a.status,
            **info,
            **score(d, a),
            pitch_projections=a.controller.pitch_projections,
            max_pitch_adjustment=a.controller.max_pitch_adjustment,
        )
        return dict(
            **summary,
            failed=int(
                not success(summary)
                or bool(info["hit"])
                or (not is_time and info["clearance_m"] < 0)
            ),
        )
    except (AssertionError, ValueError, KeyError) as e:
        return dict(**seed, status=repr(e), failed=1)


def run(dest, workers):
    dest.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as p:
        for name in ("driver", "site"):
            part = list(p.map(apply, jobs(name)))
            tl.table(dest / (name + ".csv"), sorted(part, key=lambda r: -len(r)))
            print(
                name,
                len(part),
                sum(r["failed"] for r in part),
                [
                    round(max(abs(r[k]) for r in part if r["status"] == "released"), 6)
                    for k in "error short_error cycle_wz cycle_psi_dot max_xy".split()
                ],
                flush=True,
            )


def verify(folder, reg):
    out = {}
    for kind in ["driver", "site"]:
        data = rows(folder / (kind + ".csv"))
        select(data, "label " + ID, [(z, *k) for z, k in jobs(kind)])
        out[kind] = {}
        for r in data:
            validate(r)
            old = reg[key(r, ID)]
            check(bool(r["clearance_m"]) == (kind == "site"), "clearance missing")
            if r["label"] == "nominal" or kind == "site":
                for x, value in old.items():
                    check(r[x] == value, ("room or nominal mismatch", r["label"], x))
        names = CONDITIONS if kind == "driver" else ["all"]
        for name in names:
            a = [r for r in data if name == "all" or r["label"] == name]
            diffs = [
                abs(float(r["error"]) - float(reg[key(r, ID)]["error"])) for r in a
            ]
            item = dict(
                count=len(a),
                max_change_deg=max(diffs),
                error_deg=max(abs(float(r["error"])) for r in a),
                short_deg=max(abs(float(r["short_error"])) for r in a),
                cycle_wz=max(float(r["cycle_wz"]) for r in a),
                cycle_psi_dot=max(float(r["cycle_psi_dot"]) for r in a),
            )
            if kind == "site":
                item.update(
                    min_clearance_m=min(float(r["clearance_m"]) for r in a),
                    unique_mit=len(set(r["mit_hash"] for r in a)),
                )
            out[kind][name] = item
    return out


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]))
