"""Run complete, independently checked delayed simulation batches. Does not read PPO data."""

import argparse, json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from guard_batch import schedule, recipe, STAGES, CHUNK
from guard_review import detail, ident, summarize
from stand_guard import simulate, problems, METHODS
from delay_check import CONDITIONS
from rebound import SLOW
from review import ROOT, BASE, check, rows
from measure import tl
from joint_guard import data


def stage_keys(stage):
    keys = schedule(stage)
    if stage == "focus":
        keys += [(label, SLOW) for label in CONDITIONS if (label, SLOW) not in keys]
    return keys


def catalog(stage, variant):
    if variant not in METHODS:
        raise ValueError(variant)
    keys = stage_keys(stage)
    a = recipe(stage, variant)
    for f in (
        "stand_batch.py",
        "stand_guard.py",
        "rebound.py",
        "guard_batch.py",
        "guard_review.py",
        "driver_witness.py",
        "delay_check.py",
        "independent.py",
    ):
        a["sources"][f] = sha256((ROOT / f).read_bytes()).hexdigest()
    a.update(
        size=len(keys),
        cases_sha=sha256(repr(keys).encode()).hexdigest(),
        zero_duration_s=10,
        chunk=CHUNK,
    )
    return a


def create(path, stage, variant, resume):
    desc = catalog(stage, variant)
    meta = path / "selection.json"
    if resume:
        check(
            meta.is_file() and json.loads(meta.read_text()) == desc,
            "changed run identity",
        )
    else:
        path.mkdir(exist_ok=False)
        tl.dump(meta, desc)


def validate(a, keys, variant):
    check(
        len(keys) == len(a) == len(set(keys)) > 0
        and set(detail(a)) == set(keys)
        and all(r["version"] == variant for r in a),
        "unexpected group",
    )
    for r in a:
        problems(r)


def stats(a, all_delays):
    summary = summarize(a, all_delays)
    bad = [(ident(r), problems(r)) for r in a if int(r["extended_failed"])]
    errs = np.array([abs(float(r["late_error"])) for r in a])
    return dict(
        **summary,
        extended_failed=len(bad),
        extended_affected=len({k for (_, k), _ in bad}),
        extended_failure_types=dict(
            Counter(issue for _, entries in bad for issue in entries)
        ),
        late_above_one=int((errs > 1.0).sum()),
        late_mean_abs=float(errs.mean()),
        late_p95=float(np.quantile(errs, 0.95)),
        **{
            k: max(abs(float(r[k])) for r in a)
            for k in "late_error late_drift window_v window_omega late_v late_omega late_last_ms late_wz late_heading tail_travel tail_peak_rl tail_load tail_xy_max".split()
        },
    )


def coverage(path, stage, variant):
    create(path, stage, variant, True)
    a = data(path)
    keys = stage_keys(stage)
    validate(a, keys, variant)
    check(not list(path.glob("*.part")), "interrupted output")
    return stats(a, stage != "dev")


def execute(path, stage, variant, workers, resume):
    create(path, stage, variant, resume)
    keys = stage_keys(stage)
    with ProcessPoolExecutor(workers) as pool:
        for off in range(0, len(keys), CHUNK):
            k = keys[off : off + CHUNK]
            f = path / f"data_{off:06d}.csv"
            if not f.exists():
                batch = list(
                    pool.map(simulate, [(variant, label, case) for label, case in k])
                )
                tmp = f.with_suffix(".part")
                tl.table(tmp, batch)
                validate(rows(tmp), k, variant)
                check(not f.exists(), "already published")
                tmp.rename(f)
            a = rows(f)
            validate(a, k, variant)
            bad = [r for r in a if int(r["extended_failed"])]
            print(
                stage,
                off,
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
            if bad and stage in ("dev", "focus", "stress", "short"):
                print("recheck", ident(bad[0]), problems(bad[0]), flush=True)
    s = coverage(path, stage, variant)
    print(json.dumps(s, ensure_ascii=False), flush=True)
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 33), default=8)
    p.add_argument("--version", choices=tuple(METHODS), default="bound")
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args()
    report = execute(opts.folder, opts.stage, opts.version, opts.workers, opts.resume)
    raise SystemExit(int(bool(report["extended_failed"])))
