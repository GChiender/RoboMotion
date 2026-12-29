"""Run a specified finite development or generalization set. No motor, collection or training API."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
from functools import lru_cache
import argparse, json
import numpy as np
import full_imu, independent
from last_window import Gate
from delay_check import CONDITIONS, delayed
from queue_plan import inputs, card, inspect, extra_tests, groups
from queue_series import start, blocks, check_chunks
from stand_batch import stats, validate
from stand_guard import row, problems
from queue_witness import checks
from queue_sites import TRIALS, jobs as sitejobs, compare as compare_site
from review import BASE, check, rows, load_trace
from joint_guard import data
from guard_review import detail, ident
from heading_repeat import verify_row
from measure import tl
from turning_back import EXPERIMENTS, model

from one_step import Conservative
from last_hold import Candidate
from pair_rule import model as paired_model

METHODS = (*EXPERIMENTS, "quantum", "hold")
FILES = ("queue_suite.py", "last_hold.py", "one_step.py")


@lru_cache(None)
def setup(method):
    if method not in METHODS:
        raise ValueError(method)
    if method in ("quantum", "hold"):
        return paired_model("clock"), (
            Conservative if method == "quantum" else Candidate
        )
    return model(method), Gate


def identity(name, stage):
    setup(name)
    return card(stage, name, FILES)


def folder(name, stage):
    setup(name)
    return BASE / (name + "_" + stage)


def compare_run(r, ref):
    check(set(r) <= set(ref), "missing properties")
    verify_row({k: ref[k] for k in r}, r)


def trial(job, site=None):
    name, label, k = job
    ctrl, route = setup(name)
    with (
        patch.object(full_imu, "Braked", ctrl),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        d, p, info = full_imu.motion(k, tail=500, route=route, site=site)
    return d, row(job, d, p, info)


def step(job):
    return trial(job)[1]


def summarize(a, stage):
    return stats(a, stage != "dev")


def execute(name, stage, workers, resume):
    path = folder(name, stage)
    start(path, identity(name, stage), resume)
    keys = inputs(stage)
    with ProcessPoolExecutor(workers) as pool:
        for filename, part in blocks(keys):
            f = path / filename
            if not f.exists():
                a = list(pool.map(step, ((name, label, k) for label, k in part)))
                tmp = f.with_suffix(".part")
                tl.table(tmp, a)
                validate(rows(tmp), part, name)
                check(not f.exists(), "duplicate batch")
                tmp.rename(f)
            a = rows(f)
            validate(a, part, name)
            bad = [r for r in a if int(r["extended_failed"])]
            print(
                stage,
                filename,
                len(a),
                len(bad),
                *(
                    round(max(abs(float(r[field])) for r in a), 6)
                    for field in (
                        "short_error",
                        "error",
                        "late_error",
                        "cycle_wz",
                        "cycle_psi_dot",
                        "final_peak",
                        "late_last_ms",
                    )
                ),
                flush=True,
            )
            if bad and stage not in ("new", "extra"):
                print("failed", ident(bad[0]), problems(bad[0]), flush=True)
    a = check_chunks(path, keys, name)
    q = summarize(a, stage)
    print(json.dumps(q), flush=True)
    return q["extended_failed"]


def witness(job):
    name, example, label = job
    d, a = trial((name, label, extra_tests()[example]))
    with (folder(name, "traces") / (example + "_" + label + ".npz")).open("xb") as f:
        np.savez_compressed(f, **d)
    return a


def witness_check(name):
    path = folder(name, "traces")
    bank = detail(data(folder(name, "focus")))
    a = detail(rows(path / "cases.csv"))
    check(set(a) == set(product(CONDITIONS, extra_tests().values())), "missing traces")
    out = []
    for key, k in extra_tests().items():
        for label in CONDITIONS:
            v = a[label, k]
            compare_run(v, bank[label, k])
            d = load_trace(path / (key + "_" + label + ".npz"))
            out.append(dict(name=key, label=label, **checks(d, v)))
    return out


def layout(item):
    name, site, example = item
    d, a = trial((name, *TRIALS[example]), site)
    return dict(
        site=site,
        example=example,
        geometry_pass=int(not a["hit"] and a["clearance_m"] > 0),
        **a,
    )


def layout_check(name):
    expected = {(site, example) for _, site, example in sitejobs("bound")}
    a = rows(folder(name, "sites.csv"))
    ref = detail(data(folder(name, "focus")))
    check(
        len(a) == len(expected) and expected == {(r["site"], r["example"]) for r in a},
        "layout matrix",
    )
    for r in a:
        compare_site(r, ref[ident(r)])
    return dict(
        count=len(a),
        layouts=len({r["site"] for r in a}),
        unique=len({r["final_mit"] for r in a}),
        min_clearance_m=min(float(r["clearance_m"]) for r in a),
        failures=sum(
            not int(r["geometry_pass"]) or int(r["extended_failed"]) for r in a
        ),
    )


def main():
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    p.add_argument("name", choices=METHODS)
    p.add_argument("stage", choices=(*groups, "traces", "sites"))
    p.add_argument("--workers", default=10, type=int, choices=range(1, 33))
    p.add_argument("--resume", action="store_true")
    z = p.parse_args()
    name = z.name
    if z.stage in groups:
        return execute(name, z.stage, z.workers, z.resume)
    if z.resume:
        p.error("only matrix batches can resume")
    inspect(folder(name, "focus"), "focus", name, FILES)
    with ProcessPoolExecutor(z.workers) as pool:
        if z.stage == "traces":
            path = folder(name, "traces")
            path.mkdir(exist_ok=False)
            r = list(pool.map(witness, product([name], extra_tests(), CONDITIONS)))
            tl.table(path / "cases.csv", r)
            s = witness_check(name)
            tl.table(path / "summary.csv", s)
            print(len(s), "replayed")
            return sum(int(v["extended_failed"]) for v in r)
        path = folder(name, "sites.csv")
        check(not path.exists(), "existing group")
        a = list(
            pool.map(
                layout,
                ((name, site, example) for _, site, example in sitejobs("bound")),
            )
        )
        tl.table(path, a)
        report = layout_check(name)
        print(json.dumps(report))
        return report["failures"]


if __name__ == "__main__":
    raise SystemExit(int(bool(main())))
