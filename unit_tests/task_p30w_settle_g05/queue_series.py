"""Evaluate a fixed damping rule with identical schedules and all three observation windows."""

import argparse, json
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from pair_rule import RULES, simulate
from stand_batch import stage_keys, validate, stats, catalog, STAGES
from stand_guard import problems
from review import ROOT, BASE, rows, check
from guard_review import detail, ident
from measure import tl

CHUNK = 120


def recipe(stage, name):
    if name not in RULES:
        raise ValueError(name)
    c = catalog(stage, "bound")
    for file in (
        "pair_rule.py",
        "queue_series.py",
        "idle_imu.py",
        "route_probe.py",
        "stage_compare.py",
    ):
        c["sources"][file] = sha256((ROOT / file).read_bytes()).hexdigest()
    c.update(version=name, chunk=CHUNK)
    return c


def start(path, c, resume):
    f = path / "selection.json"
    if resume:
        check(
            f.is_file() and json.loads(f.read_text()) == c,
            "inputs or implementation changed",
        )
    else:
        path.mkdir(exist_ok=False)
        tl.dump(f, c)


def blocks(k):
    for i in range(0, len(k), CHUNK):
        yield f"data_{i:06d}.csv", k[i : i + CHUNK]


def check_chunks(path, keys, name):
    check(
        set(path.glob("data_*.csv")) == {path / f for f, _ in blocks(keys)}
        and not list(path.glob("*.part")),
        "missing, extra or interrupted block",
    )
    a = []
    for f, part in blocks(keys):
        b = rows(path / f)
        validate(b, part, name)
        a.extend(b)
    check(len(detail(a)) == len(keys), "duplicated job")
    return a


def inspect_group(path, stage, name):
    start(path, recipe(stage, name), True)
    return check_chunks(path, stage_keys(stage), name)


def execute(path, stage, name, workers, resume):
    start(path, recipe(stage, name), resume)
    keys = stage_keys(stage)
    with ProcessPoolExecutor(workers) as pool:
        for filename, part in blocks(keys):
            f = path / filename
            if not f.exists():
                job = ((name, label, k) for label, k in part)
                a = list(pool.map(simulate, job))
                tmp = f.with_suffix(".part")
                tl.table(tmp, a)
                validate(rows(tmp), part, name)
                check(not f.exists(), "duplicate output")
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
                    round(max(abs(float(r[k])) for r in a), 6)
                    for k in [
                        "short_error",
                        "error",
                        "late_error",
                        "cycle_wz",
                        "cycle_psi_dot",
                        "final_peak",
                        "late_last_ms",
                    ]
                ),
                flush=True,
            )
            if bad and stage not in ("new", "extra"):
                print(ident(bad[0]), problems(bad[0]), flush=True)
    a = check_chunks(path, keys, name)
    summary = stats(a, stage != "dev")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("rule", choices=RULES)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--workers", type=int, default=10, choices=range(1, 33))
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args()
    s = execute(
        BASE / (opts.rule + "_" + opts.stage),
        opts.stage,
        opts.rule,
        opts.workers,
        opts.resume,
    )
    raise SystemExit(int(bool(s["extended_failed"])))
