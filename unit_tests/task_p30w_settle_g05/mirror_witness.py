"""Rerun paired directional extrema and verify pose, accepted commands, and physical fingerprints."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np

from brake_mirror import BASE, SOURCES, saved, grid, run, contract
from heading_repeat import verify_row
from measure import tl
from mid_times import DEST, yaw_radians
from review import check, close, rows, load_trace

EVIDENCE = BASE / "mirror_witness"
METRICS = (
    "error",
    "at_zero",
    "at100",
    "peak",
    "xy",
    "wheel_peak",
    "max_wz",
    "max_heading",
)


@lru_cache(None)
def positions():
    return {key: i for i, key in enumerate(grid())}


def tag(r):
    k = (int(r["case"]), r["label"], str(r["mu"]))
    check(r["version"] in SOURCES and k in positions(), "unregistered profile")
    return r["version"], positions()[k]


def targets(data):
    bank = {tag(r): r for r in data}
    check(data and len(bank) == len(data), "duplicate profile")
    reasons = {}

    def include(index, field):
        for name in SOURCES:
            for j in (index, index ^ 1):
                reasons.setdefault((name, j), set()).add(field)

    for (name, index), r in bank.items():
        check(
            (name, index ^ 1) in bank and all((v, index) in bank for v in SOURCES),
            "not a pair",
        )
        if int(r["issue"]):
            include(index, "physical")
    for name in SOURCES:
        for parity in (0, 1):
            group = [i for m, i in bank if m == name and i % 2 == parity]
            for k in METRICS:
                include(max(group, key=lambda i: abs(float(bank[name, i][k]))), k)

            def shift(i):
                return abs(float(bank[name, i]["error"])) - abs(
                    float(bank[name, i]["old_error"])
                )

            include(max(group, key=shift), "largest_regression")
            include(min(group, key=shift), "largest_improvement")
    return {k: " ".join(sorted(v)) for k, v in sorted(reasons.items())}


def check_body(r, z):
    _, index = tag(r)
    i, label, mu = grid()[index]
    original = load_trace(DEST / f"{label}_{i:03d}_{mu}.npz")
    check(
        z["body"].shape == (373, 10)
        and z["accepted"].shape == (93,)
        and z["clocks"].shape == (94, 6)
        and all(np.isfinite(z[k]).all() for k in ("body", "accepted", "clocks")),
        "bad record",
    )
    check(
        np.array_equal(z["accepted"], original["accepted"])
        and str(original["physical_sha"]) == r["original_sha"]
        and str(original["raw_sha"]) == r["source"],
        "original reference",
    )
    if int(r["unchanged"]):
        check(
            all(
                np.array_equal(z[k], original[k])
                for k in ("body", "accepted", "clocks")
            ),
            "untouched signal",
        )
    close(
        z["accepted"],
        contract.shape(contract.source(contract.PLAN[i]))[-93:],
        "profile receipt",
    )
    close(
        z["clocks"][0, :3],
        [float(r[k]) for k in ("main_clock", "offset", "slow_clock")],
        "first phase",
    )
    close(np.linalg.norm(z["body"][:, 6:], axis=1), 1, "pose norm")
    heading = np.degrees(yaw_radians(z))
    goal = np.degrees(z["accepted"].sum() * 0.02)
    final = np.median(heading[272:369:4])
    vals = [goal, heading[72] - goal, heading[92] - goal, final - goal, final]
    close(
        vals,
        [float(r[k]) for k in ("goal", "at_zero", "at100", "error", "final")],
        "physical check",
    )
    return dict(
        case=i,
        label=label,
        mu=mu,
        terminal_error=vals[3],
        max_5ms=float(abs(heading[72:] - goal).max()),
        unchanged=int(r["unchanged"]),
        signature=r["physical_sha"],
    )


def file(job):
    name, pos = job
    return EVIDENCE / f"{name}_{pos:05d}.npz"


def replay(item):
    job, raw = item
    dest = file(job)
    if not dest.exists():
        r, q = run(job)
        verify_row(raw, r)
        check_body(raw, q)
        tmp = dest.with_suffix(".part")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **q)
        check_body(raw, load_trace(tmp))
        check(not dest.exists(), "duplicate")
        tmp.rename(dest)
    return 1


def verify(workers=None, resume=False):
    data = saved()
    bank = {tag(r): r for r in data}
    plan = targets(data)
    if workers:
        EVIDENCE.mkdir(exist_ok=resume)
        with ProcessPoolExecutor(workers) as pool:
            check(
                sum(pool.map(replay, ((j, bank[j]) for j in plan))) == len(plan),
                "incomplete replay",
            )
    check(
        set(EVIDENCE.glob("*.npz")) == {file(k) for k in plan}
        and not list(EVIDENCE.glob("*.part")),
        "witness set",
    )
    results = [
        dict(
            version=j[0],
            index=j[1],
            reason=reason,
            **check_body(bank[j], load_trace(file(j))),
        )
        for j, reason in plan.items()
    ]
    dst = EVIDENCE / "verified.csv"
    if workers and not dst.exists():
        tl.table(dst, results)
    for a, b in zip(rows(dst), results, strict=True):
        verify_row(a, b)
    return dict(
        repeated=len(plan),
        directions=len(plan) // 2,
        paired_inputs=len(plan) // 4,
        unchanged=sum(v["unchanged"] for v in results),
    )


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    opts = cli.add_mutually_exclusive_group(required=True)
    opts.add_argument("--check", action="store_true")
    opts.add_argument("--workers", type=int, choices=range(1, 31))
    cli.add_argument("--resume", action="store_true")
    opt = cli.parse_args()
    print(json.dumps(verify(opt.workers, opt.resume)))
