"""Compare the same archived MIT inputs on four integration grids, with fixed physical clocks."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import json
import numpy as np

import brake_native as native
from physics_grid import FACTORS, OUTER, refine
from review import BASE, ROOT, check, key, load_trace, rows
from heading_repeat import verify_row
from queue_series import start
from audit import save, check_same

ORIGINAL = BASE / "mit_native"
STORE = BASE / "solver_native"
RESULT = BASE / "solver_native_report"
FIELDS = (
    "imu_age_ms",
    "state_age_ms",
    "applied_sha",
    "sample_sha",
    "origin_ns",
    "initial_ns",
    "board_offset_ms",
)
STATES = ("exported", "incomplete")


@lru_cache(None)
def schedule():
    jobs = tuple(k for k in native.jobs() if k[-1] == "board")
    check(len(set(jobs)) == len(jobs) == 240, "board coverage")
    return jobs


@lru_cache(None)
def bank():
    a = rows(ORIGINAL / "manifest.csv")
    d = {key(t, native.TAG): t for t in a if t["origin"] == "board"}
    check(
        set(d) == {tuple(map(str, k)) for k in schedule()} and len(d) == len(a) // 2,
        "archive manifest",
    )
    return d


def source(k):
    check(k in schedule(), "not a board event")
    return bank()[tuple(map(str, k))]


@lru_cache(None)
def load():
    return native.checked_data()


def digest(d):
    h = sha256()
    for k in sorted(d):
        v = d[k]
        h.update(repr((k, v.shape, str(v.dtype))).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def metadata(ref):
    return {
        f: (
            int(ref[f])
            if f.endswith("_ns")
            else float(ref[f])
            if f.endswith("_ms")
            else ref[f]
        )
        for f in FIELDS
    }


def score(k, f, d):
    check(f in FACTORS, "invalid resolution")
    ref = source(k)
    baseline = load_trace(ORIGINAL / native.filename(k))
    check(
        set(d) == set(baseline) and d["u"].tobytes() == baseline["u"].tobytes(),
        "different applied commands",
    )
    if f == 1:
        check(digest(d) == digest(baseline), "different original trace")
    if k[3] == 0:
        check(np.array_equal(d["init"], baseline["init"]), "different initial state")
    raw, events = load()
    c = events[k[0]]
    manifest, windows, axes = native.stats(k, c, raw, d, metadata(ref))
    check(
        manifest["source"]
        == ref["source"]
        == ("exported" if k[0] in ("D02", "D04", "D05") else "incomplete"),
        "crossed archive status",
    )
    if f == 1:
        verify_row(ref, manifest)
    prefix = dict(factor=f, step_ms=OUTER * 1000 / f)
    return (
        dict(**prefix, **manifest, trace_sha=digest(d)),
        [dict(**prefix, **r) for r in windows],
        [dict(**prefix, **r) for r in axes],
    )


def filename(k, f):
    if f == 1:
        return ORIGINAL / native.filename(k)
    return STORE / (str(f) + "_" + native.filename(k))


def generate(job):
    k, f = job
    dest = filename(k, f)
    raw, ev = load()
    ref = source(k)
    with refine(f) as run:
        d, meta = native.trial(raw, ev[k[0]], *k[1:])
    check(
        run["calls"] == native.N + k[3] * native.MS // native.STEP
        and run["inner"] == run["calls"] * f
        and run["worlds"] == 1,
        "wrong clock",
    )
    check(meta == metadata(ref), "different board timestamps or MIT")
    score(k, f, d)
    if not dest.exists():
        check(f != 1, "missing baseline")
        temp = dest.with_suffix(".part")
        with temp.open("xb") as w:
            np.savez_compressed(w, **d)
        check(
            digest(load_trace(temp)) == digest(d) and not dest.exists(),
            "replay archive",
        )
        temp.rename(dest)
    check(digest(load_trace(dest)) == digest(d), "divergent rerun")
    return dict(**native.identity(k), factor=f, trace_sha=digest(d), **run)


def ranges(a):
    check(
        tuple(x["factor"] for x in a) == FACTORS
        and len(
            {
                key(r, native.TAG + " source actual_deg start_ms end_ms state_n imu_n")
                for r in a
            }
        )
        == 1
        and a[0]["start_ms"] == 0
        and a[0]["end_ms"] == 600,
        "changed contrast",
    )
    t = a[0]
    v = [float(x["yaw_delta_deg"]) for x in a]
    check(np.isfinite(v).all(), "bad error")
    return dict(zip(native.TAG.split(), key(t, native.TAG), strict=True)) | dict(
        source=t["source"],
        actual=t["actual_deg"],
        **{"error_" + str(f): value for f, value in zip(FACTORS, v, strict=True)},
        yaw_range=max(v) - min(v),
        max_abs=max(map(abs, v)),
        min_abs=min(map(abs, v)),
        diff12=abs(v[1] - v[0]),
        diff24=abs(v[2] - v[1]),
        diff48=abs(v[3] - v[2]),
    )


def summary(a):
    check(a, "empty group")
    return dict(
        conditions=len(a),
        mae={str(f): fmean(abs(r["error_" + str(f)]) for r in a) for f in FACTORS},
        mean_range=fmean(r["yaw_range"] for r in a),
        max_range=max(r["yaw_range"] for r in a),
        within_half=sum(r["yaw_range"] <= 0.5 for r in a),
        decreasing=sum(r["diff12"] >= r["diff24"] >= r["diff48"] for r in a),
        **{k: fmean(r[k] for r in a) for k in ("diff12", "diff24", "diff48")},
    )


def recipe():
    files = [
        ROOT / f
        for f in (
            "solver_native.py",
            "physics_grid.py",
            "原频MIT积分步长对照计划.md",
            "brake_native.py",
        )
    ] + [
        Path(native.rep.__file__),
        ORIGINAL / "manifest.csv",
        ORIGINAL / "windows.csv",
        ORIGINAL / "axes.csv",
    ]
    return dict(
        hashes={f.name: sha256(f.read_bytes()).hexdigest() for f in files},
        jobs=len(schedule()) * len(FACTORS),
        inputs=sha256(repr(schedule()).encode()).hexdigest(),
    )


def build():
    start(STORE, recipe(), True)
    check(
        set(STORE.glob("*.npz"))
        == {filename(k, f) for k in schedule() for f in FACTORS[1:]}
        and not list(STORE.glob("*.part")),
        "resolution archive",
    )
    proof = rows(STORE / "receipt.csv")
    check(len(proof) == len(FACTORS) * len(schedule()), "missing integration record")
    pos = 0
    measured = []
    per_axis = []
    pairs = []
    stamps = []
    for k in schedule():
        local = []
        for f in FACTORS:
            m, w, a = score(k, f, load_trace(filename(k, f)))
            q = proof[pos]
            pos += 1
            steps = native.N + k[3] * native.MS // native.STEP
            check(
                key(q, native.TAG) == tuple(map(str, k))
                and int(q["factor"]) == f
                and q["trace_sha"] == m["trace_sha"]
                and int(q["calls"]) == steps
                and int(q["inner"]) == f * steps
                and int(q["worlds"]) == 1
                and float(q["min_solref"]) > 2 * OUTER,
                "physical receipt",
            )
            stamps.append(m)
            measured.extend(w)
            per_axis.extend(a)
            local.append(w[-1])
        pairs.append(ranges(local))
    for name, table in (("windows", measured), ("axes", per_axis)):
        original = [
            r for r in rows(ORIGINAL / (name + ".csv")) if r["origin"] == "board"
        ]
        for a, b in zip(original, [r for r in table if r["factor"] == 1], strict=True):
            verify_row(
                a, {k: v for k, v in b.items() if k not in ("factor", "step_ms")}
            )
    check(
        len(measured) == 4800 and len(per_axis) == 76800, "missing measurement windows"
    )
    report = {s: summary([r for r in pairs if r["source"] == s]) for s in STATES}
    report.update(
        by_event={
            i: summary([r for r in pairs if r["event"] == i]) for i in native.LABELS
        },
        clips=sum(int(m["clips"]) for m in stamps),
        pre_clips=sum(int(m["pre_clips"]) for m in stamps),
        partial_separate=True,
        hardware=False,
        training=False,
        holdout_read=False,
    )
    return report, dict(
        manifest=stamps,
        windows=measured,
        axes=per_axis,
        pairs=pairs,
        nominal=[r for r in pairs if r["queue"] == "nominal" and r["mu"] == 0.7],
    )


def write_proof(workers, resume):
    spec = recipe()
    start(STORE, spec, resume)
    bank()
    load()
    jobs = [(k, f) for k in schedule() for f in FACTORS]
    proof = []
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(generate, jobs), 1):
            proof.append(r)
            if i % 120 == 0:
                print("verified", i, flush=True)
    check(spec == recipe(), "sources changed")
    path = STORE / "receipt.csv"
    if not path.exists():
        native.tl.table(path, proof)
    for row, ref in zip(rows(path), proof, strict=True):
        verify_row(row, ref)


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    opts = cli.add_mutually_exclusive_group(required=True)
    opts.add_argument("--workers", type=int, choices=range(1, 31))
    opts.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    opt = cli.parse_args()
    if opt.workers:
        write_proof(opt.workers, opt.resume)
    report, tables = build()
    if opt.workers and not RESULT.exists():
        save(RESULT, report, tables)
    else:
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "native"
            save(d, report, tables)
            check_same(RESULT, d)
    print(json.dumps(report, allow_nan=False))
