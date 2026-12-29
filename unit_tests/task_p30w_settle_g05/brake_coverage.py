"""Offline diagnostic of whether a fixed signed braking probe clears ±2° in all 24 conditions."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from audit import save, check_same
from contrast_report import SURFACES, signed_values
from delay_check import CONDITIONS
from review import BASE, check, key, rows, select
from timing_pairs import PAIR
from objective import DRIFT

FOLDER = BASE / "brake_coverage"
CELLS = tuple(product(CONDITIONS, SURFACES))
CASES = tuple(map(str, range(200)))
PROBE = PAIR + " sign"


def same(x, y):
    return math.isclose(float(x), float(y), abs_tol=2e-10, rel_tol=0)


def compare(before, after):
    check(
        len(before) == len(after) > 0
        and all(math.isfinite(v) for v in (*before, *after)),
        "nonfinite or incomplete contrast",
    )
    gains = [abs(b) - abs(a) for b, a in zip(before, after, strict=True)]
    check(min(gains) > 0, "not a common improvement")
    n = sum(abs(x) > 2 for x in before)
    m = sum(abs(x) > 2 for x in after)
    return dict(
        above_before=n,
        above_after=m,
        recovered=int(n > 0 and m == 0),
        peak_before=max(map(abs, before)),
        peak_after=max(map(abs, after)),
        min_gain=min(gains),
    )


def condition_set(data):
    by = select(data, "case label mu", product(CASES, CONDITIONS, SURFACES))
    nominal = select(
        rows(BASE / "preflight/mid.csv"), "case mu", product(CASES, SURFACES)
    )
    for label in CONDITIONS:
        delayed = select(
            rows(BASE / f"delays/mid_{label}.csv"), "case mu", product(CASES, SURFACES)
        )
        for (i, mu), a in delayed.items():
            r = by[i, label, mu]
            base = nominal[i, mu]
            goal = float(r["goal"])
            error = float(r["error"])
            check(
                key(a, "label issue physical_sha") == (label, "0", r["physical_sha"])
                and key(a, "history n gap rate raw_sha")
                == key(base, "history n gap rate raw_sha")
                and key(base, "history n gap rate phase_index")
                == key(r, "history n gap rate phase")
                and same(goal, base["area_deg"])
                and same(float(r["final"]) - goal, error)
                and same(error, a["angle_deg"])
                and same(float(r["at_zero"]) + float(r["first100"]), r["at100"])
                and same(float(r["at100"]) + float(r["later"]), error),
                "unmatched stop window",
            )
            if label == "nominal":
                check(
                    same(error, base["error_deg"])
                    and base["physical_sha"] == r["physical_sha"],
                    "baseline",
                )
    return by


def fixed_directions(by):
    # The original elimination kept only mode/window pairs with a common nominal sign.
    ids = [
        key(r, PAIR)
        for r in rows(BASE / "preflight/across_mu.csv")
        if r["same_sign_improves_all"] == "1"
    ]
    nominal = {key(r, PAIR + " mu"): r for r in rows(BASE / "preflight/coupled.csv")}
    groups = {
        label: signed_values(
            label, rows(BASE / f"timing_pairs/{label}.csv"), ids, nominal
        )
        for label in CONDITIONS
    }
    direction = select(
        [r for r in rows(BASE / "results/directions.csv") if r["scope"] == "all"],
        PAIR,
        ids,
    )
    scores = [
        r for r in rows(BASE / "results/objective_cross.csv") if r["scope"] == "all"
    ]
    costs = {key(r, PROBE): r for r in scores}
    check(len(costs) == len(scores) and len(ids) == 980, "signed action inventory")
    out = []
    for k in ids:
        vals = [x for label in CONDITIONS for x in groups[label][k]]
        before = [float(by[k[0], *c]["error"]) for c in CELLS]
        check(
            all(same(r[0], v) for r, v in zip(vals, before, strict=True)),
            "changed reference",
        )
        for sign, col, field in [(1, 1, "positive"), (-1, 2, "negative")]:
            after = [r[col] for r in vals]
            common = all(abs(r[0]) > abs(r[col]) for r in vals)
            check(int(direction[k][field]) == common, "wrong sign or condition")
            if not common:
                continue
            rec = compare(before, after)
            action = (*k, str(sign))
            cross = costs.get(action)
            joint = strict = False
            if cross is not None:
                joint = rec["min_gain"] > DRIFT and float(cross["return_gain"]) > DRIFT
                strict = (
                    joint
                    and min(
                        float(cross[f]) for f in ("peak_gain", "xy_gain", "tilt_gain")
                    )
                    >= -DRIFT
                )
                check(
                    same(cross["angle_gain"], rec["min_gain"])
                    and joint == int(cross["joint"])
                    and strict == int(cross["strict"]),
                    "objective mismatch",
                )
            out.append(
                dict(zip(PROBE.split(), action, strict=True))
                | dict(angle=1, joint=int(joint), strict=int(strict), **rec)
            )
    check({key(r, PROBE) for r in out} >= costs.keys(), "unknown objective keys")
    return out


def breakdown(a):
    return dict(
        profiles=len(a),
        above=sum(r["outside"] for r in a),
        nominal_bad=sum(r["nominal"] for r in a),
        nominal_pass=sum(r["nominal"] == 0 for r in a),
        all_pass=sum(r["outside"] == 0 for r in a),
        all_bad=sum(r["outside"] == len(CELLS) for r in a),
        new_bad=sum(r["nominal"] == 0 and r["outside"] > 0 for r in a),
    )


def build():
    by = condition_set(rows(BASE / "mid_times/profiles.csv"))
    ds = fixed_directions(by)
    idx = defaultdict(list)
    for r in ds:
        idx[r["case"]].append(r)
    stats = []
    metrics = ("angle", "joint", "strict")
    for i in CASES:
        cells = [by[i, *c] for c in CELLS]
        over = [abs(float(v["error"])) > 2 for v in cells]
        rec = {k: cells[0][k] for k in "case rate n history gap phase".split()}
        rec.update(
            nominal=sum(
                v for v, (lab, _) in zip(over, CELLS, strict=True) if lab == "nominal"
            ),
            outside=sum(over),
            smallest=min(abs(float(v["error"])) for v in cells),
            largest=max(abs(float(v["error"])) for v in cells),
        )
        for m in metrics:
            group = [r for r in idx[i] if r[m]]
            check(all(r["above_before"] == sum(over) for r in group), "changed score")
            rec[m] = len(group)
            rec[m + "_fewer"] = sum(r["above_after"] < r["above_before"] for r in group)
            rec[m + "_recovered"] = sum(r["recovered"] for r in group)
        stats.append(rec)
    at_stage = [
        sum(abs(float(v[k])) > 2 for v in by.values())
        for k in ("at_zero", "at100", "error")
    ]
    totals = breakdown(stats)
    check(at_stage[-1] == totals["above"], "grid")
    summary = dict(
        conditions=len(CELLS),
        trials=len(by),
        nominal_trials=len(CASES) * len(SURFACES),
        at_stage=at_stage,
        **totals,
        left=breakdown([x for x in stats if float(x["rate"]) > 0]),
        right=breakdown([x for x in stats if float(x["rate"]) < 0]),
        training=False,
        holdout_read=False,
        hardware=False,
    )
    reference = {
        r["metric"]: r
        for r in rows(BASE / "results/coverage.csv")
        if r["scope"] == "all"
    }
    for m in metrics:
        covered = [r for r in stats if r[m]]
        q = reference[m]
        check(
            len(covered) == int(q["profiles"])
            and sum(r[m] for r in covered) == int(q["actions"]),
            "different sensitivity",
        )
        summary[m] = dict(
            directions=int(q["actions"]),
            covered=len(covered),
            includes_failure=sum(r["outside"] > 0 for r in covered),
            fewer=sum(r[m + "_fewer"] > 0 for r in covered),
            recovered=sum(r[m + "_recovered"] > 0 for r in covered),
        )
    return summary, dict(
        profiles=stats, directions=ds, strict=[r for r in ds if r["strict"]]
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = p.parse_args()
    summary, tables = build()
    if args.write:
        save(FOLDER, summary, tables)
    else:
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "report"
            save(dst, summary, tables)
            check_same(FOLDER, dst)
    print(json.dumps(summary, allow_nan=False))
