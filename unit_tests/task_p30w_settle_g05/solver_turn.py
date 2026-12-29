"""Numerical refinement on every rejected waypoint action plus its paired reference."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from approach_batch import HERE
from audit import save, check_same
from driver_witness import rates
from entry_proof import VERSIONS, rerun, read_saved, select, review
from motion_catalog import read_case
from guard_review import ident
from heading_repeat import verify_row
from physics_grid import refine, FACTORS
from queue_totals import checks
from review import BASE, check, close, rows, load_trace

OUT = BASE / "solver_turn"
RAW = BASE / "solver_turn_traces"


def select_jobs(scopes):
    check(scopes in ({"screen"}, {"screen", "development"}), "unregistered source")
    pairs = {("short-02073", "entry_room")}
    for tag in sorted(scopes):
        for r in rows(HERE / ("review_" + tag) / "failures.csv"):
            check(
                r["scope"] == tag and r["version"] in VERSIONS and int(r["fail"]) == 1,
                "invalid failure",
            )
            pairs.add((r["case"], r["version"]))
    pairs.update({(code, "fading") for code, _ in pairs})
    return [(code, name, f) for code, name in sorted(pairs) for f in FACTORS]


@lru_cache(None)
def original(code, name):
    base = read_case(code)
    if name == "fading":
        return base
    k = ident(base)
    return read_saved(name, select(name, k), k)


def speed_observation(d, r):
    """Keep the same 0.5 ms scoring clock even for smaller physical timesteps."""
    n, j = int(d["off"]), int(d["start"])
    run = 40 * n
    stop = run + 40 * 200
    wz = d["body"][:stop, 5]
    heading = rates(d)[:stop]
    imu = d["packet"][:, 2]
    ctr = d["gyro"][1 : n + 1, 2]
    check(
        0 < j < n and len(wz) == stop and len(imu) == n * 4 and len(ctr) == n,
        "speed clock",
    )
    close(imu[1:], wz[9 : run - 1 : 10], "IMU sample phase")
    close(ctr, imu[3::4], "decision sample")
    close(
        [0.5 * np.count_nonzero(abs(y) > 1.3) for y in (wz, heading)],
        [float(r[k]) for k in ("cycle_over_ms", "cycle_psi_ms")],
        "speed excursions",
    )
    i = int(np.argmax(abs(wz[:run])))
    return dict(
        active_z_ms=float(0.5 * np.count_nonzero(abs(wz[:run]) > 1.3)),
        active_heading_ms=float(0.5 * np.count_nonzero(abs(heading[:run]) > 1.3)),
        peak_restart_ms=(i + 1) * 0.5 - 20 * j,
        peak_2khz=float(abs(wz[i])),
        peak_200hz=float(max(abs(imu))),
        peak_50hz=float(max(abs(ctr))),
        hits_200hz=int(np.count_nonzero(abs(imu) > 1.3)),
        hits_50hz=int(np.count_nonzero(abs(ctr) > 1.3)),
    )


def details(job, r, d, info):
    code, name, factor = job
    source = original(code, name)
    check(
        ident(source) == ident(r) and r["version"] == name and factor in FACTORS,
        "changed action",
    )
    n = 40 * (len(d["request"]) + 65)
    check(
        info["calls"] == n
        and info["inner"] == factor * n
        and info["worlds"] == 1
        and info["min_solref"] > 0.001,
        "solver clock",
    )
    if factor == 1:
        verify_row(source, r)
    a = review(d, r)
    q = checks(r)
    return dict(
        case=code,
        version=name,
        factor=factor,
        step_ms=0.5 / factor,
        off=int(d["off"]),
        **speed_observation(d, r),
        **{
            k: float(r[k])
            for k in (
                "first_s",
                "active_s",
                "first_error",
                "gap_turn",
                "release_deg",
                "fine_release",
                "short_error",
                "error",
                "late_error",
                "relative_error",
                "cycle_rl_20n",
                "max_xy",
            )
        },
        wheel_peak=q["wheel_max"],
        heading=q["heading"],
        gyro=q["peak"],
        max_load=q["all_peak"],
        max_error=q["all_angles"],
        outside=a["fail"],
        angle_fail=int(q["angle_fail"]),
        reason=a["issues"],
        imu=r["packet_hash"],
        drive=r["final_mit"],
        **info,
    )


def row_summary(v):
    check(
        [r["factor"] for r in v] == list(FACTORS)
        and len({(r["case"], r["version"]) for r in v}) == 1,
        "non-paired angle test",
    )
    late = [r["late_error"] for r in v]
    check(np.isfinite(late).all(), "missing angle")
    flags = [r["outside"] for r in v]
    return dict(
        case=v[0]["case"],
        version=v[0]["version"],
        fails=sum(flags),
        angle_fails=sum(r["angle_fail"] for r in v),
        class_changed=int(len(set(flags)) > 1),
        off_changed=int(len({r["off"] for r in v}) > 1),
        range_deg=max(late) - min(late),
        **{f"late_{r['factor']}": r["late_error"] for r in v},
    )


def names(job):
    stem = "_".join(map(str, job))
    return RAW / (stem + ".npz"), RAW / (stem + ".json")


def run(job):
    code, name, f = job
    a, b = names(job)
    check(not a.exists() and not b.exists(), "duplicate")
    with refine(f) as info:
        d, r = rerun(name, ident(original(code, name)))
    result = details(job, r, d, info)
    with a.open("xb") as stream:
        np.savez_compressed(stream, **d)
    with b.open("x") as stream:
        json.dump(dict(info=info, record=r), stream, allow_nan=False)
    return result


def inspect(job):
    a, b = names(job)
    receipt = json.loads(b.read_text())
    return details(job, receipt["record"], load_trace(a), receipt["info"])


def main(args):
    jobs = select_jobs({"screen", "development"})
    if args.workers:
        RAW.mkdir(exist_ok=args.resume)
        pending = [
            j for j in jobs if not (args.resume and all(p.is_file() for p in names(j)))
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            for r in pool.map(run, pending):
                print(
                    r["case"], r["version"], r["factor"], r["late_error"], r["reason"]
                )
    check(set(RAW.iterdir()) == {p for j in jobs for p in names(j)}, "missing witness")
    records = list(map(inspect, jobs))
    groups = [row_summary(records[i : i + 4]) for i in range(0, len(records), 4)]
    summary = dict(
        count=len(records),
        actions=len({j[0] for j in jobs}),
        pairs=len(groups),
        decisions_changed=sum(r["class_changed"] for r in groups),
        longest_span=max(r["range_deg"] for r in groups),
        failures={
            str(f): sum(r["outside"] for r in records if r["factor"] == f)
            for f in FACTORS
        },
        no_training=True,
    )
    tables = dict(conditions=records, groups=groups)
    if args.workers and not OUT.exists():
        save(OUT, summary, tables)
    with TemporaryDirectory() as tmp:
        other = Path(tmp) / "repeat"
        save(other, summary, tables)
        check_same(OUT, other)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--workers", type=int, choices=range(1, 31))
    grp.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args())
