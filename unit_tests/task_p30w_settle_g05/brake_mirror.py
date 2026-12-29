"""Analytic G05 development profiles only. Vary the existing direction frequency, never fit it."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch
import inspect
import json
import numpy as np

from core_v03 import controller, continuous
from core_v03.controller import TURNS
from preflight import Observed, bind, contract, Transfer
from mid_times import reconstruct, yaw_radians
from delay_check import CONDITIONS, delayed
from brake_coverage import SURFACES, condition_set, same
from review import BASE, ROOT, check, close, fingerprint, rows
from queue_series import start
from measure import tl

HERE = BASE / "brake_mirror"
SOURCES = {"left": 1, "right": -1}
FREQ = {k: v[0] for k, v in TURNS.items()}
BATCH = 48


@lru_cache(None)
def pair_ids(scope):
    check(scope in ("phase", "length", "both"), "unknown pairing")
    fields = {
        "phase": ("phase_index",),
        "length": ("n",),
        "both": ("phase_index", "n"),
    }[scope]

    def side(s):
        index = {
            tuple(c[k] for k in ("history", "gap", *fields)): i
            for i, c in enumerate(contract.PLAN)
            if s * c["rate"] > 0
        }
        check(len(index) == 100, "nonunique direction")
        return index

    a, b = side(1), side(-1)
    pairs = tuple(sorted((i, b[k]) for k, i in a.items() if k in b))
    if scope != "phase":
        for i, j in pairs:
            left, right = [contract.PLAN[k] for k in (i, j)]
            check(
                np.array_equal(contract.source(left), -contract.source(right))
                and np.array_equal(
                    contract.rep.plan(left)[0], -contract.rep.plan(right)[0]
                ),
                "not a mirror command",
            )
    return pairs


@lru_cache(None)
def grid():
    data = tuple(
        (i, k, m)
        for p in pair_ids("both")
        for k, m, i in product(CONDITIONS, SURFACES, p)
    )
    check(len(set(data)) == len(data) == 2880, "condition set")
    return data


@contextmanager
def common(name):
    check(
        name in SOURCES and TURNS is continuous.TURNS is controller.TURNS,
        "unregistered input",
    )
    saved = TURNS.copy()
    check(FREQ == {s: r[0] for s, r in saved.items()}, "frequency already overridden")
    hz = FREQ[SOURCES[name]]
    try:
        with patch.dict(TURNS, {s: (hz, w) for s, (_, w) in saved.items()}):
            yield
    finally:
        check(all(TURNS[s] is saved[s] for s in saved), "frequency was not restored")


@lru_cache(None)
def baseline():
    return condition_set(rows(BASE / "mid_times/profiles.csv"))


def plan():
    sources = {
        ROOT / q
        for q in (
            "brake_mirror.py",
            "brake_coverage.py",
            "G05左右转配对计划.md",
            "mid_times.py",
            "preflight.py",
            "delay_check.py",
            "queue_series.py",
        )
    }
    sources.update(
        (
            BASE / "mid_times/profiles.csv",
            Path(controller.__file__).with_name("wave.json"),
            Path(contract.__file__),
            Path(contract.design.__file__),
        )
    )
    sources.update(
        Path(inspect.getfile(k))
        for k in (*Transfer.__mro__[:-1], Observed.__bases__[0])
    )
    return dict(
        inputs=sha256(repr(grid()).encode()).hexdigest(),
        count=len(grid()),
        hz={k: FREQ[v] for k, v in SOURCES.items()},
        hashes={
            str(p.relative_to(ROOT.parents[1])): sha256(p.read_bytes()).hexdigest()
            for p in sorted(sources)
        },
    )


def item(index):
    check(isinstance(index, int) and 0 <= index < len(grid()), "condition index")
    i, k, m = grid()[index]
    c = contract.PLAN[i]
    ref = baseline()[str(i), k, m]
    return i, k, m, c, ref


def unaffected(name, c):
    return int(c["history"] != "opposite" and SOURCES[name] * c["rate"] > 0)


def run(job):
    name, index = job
    i, label, mu, c, base = item(index)
    raw = contract.source(c)
    seq = contract.rep.plan(c)[0]
    Observed.frames = len(seq) + 65
    Observed.taps = []
    with bind(), common(name):
        contract.design.World = delayed(Observed, label)
        s, tr = contract.run_ref(seq, c, float(mu), False)
        (w,) = Observed.taps
        check(
            s["active"] == 18
            and s["width"] == 271
            and w.tick == 40 * Observed.frames
            and s["steps"] == Observed.frames,
            "missing control",
        )
        close(
            w.refs[:, 1],
            np.r_[np.zeros(65), contract.shape(raw)],
            "accepted trajectory changed",
        )
        close(w.refs[:, 0], w.refs[:, 1], "receipt")
        end = w.samples[-1000:, :6]
        body = w.samples
        check(np.isfinite(body).all(), "non-finite state")
        qw, x, y, z = body[:, 6:].T
        gy, gz = -2 * (y * z + qw * x), 2 * (x * x + y * y) - 1
        check(np.max(gz) < -0.65, "invalid tilt")
        heading = np.abs((gy * body[:, 4] + gz * body[:, 5]) / (gy**2 + gz**2))
        active = body[-93 * 40 - 1 :: 10]
        accepted = w.refs[-93:, 1]
        clocks = tr["clocks"][-94:]
        pos = tr["qpos"][-94:, :2]
        check(
            active.shape == (373, 10)
            and np.array_equal(active[::4, 6:], tr["qpos"][-94:, 3:7]),
            "angle origin",
        )
        record = dict(
            body=active.copy(), accepted=accepted.copy(), clocks=clocks.copy()
        )
        diag = reconstruct(yaw_radians(record)[::4], accepted)
        close(
            [s["area_deg"], s["final_deg"], s["error_deg"]],
            [diag["goal"], diag["final"], diag["error"]],
            "independent reconstruction",
        )
        check(w.decision_limit == s["limits"], "target count")
        speed, rate = (
            float(np.max(np.linalg.norm(v, axis=1))) for v in np.split(end, 2, axis=1)
        )
        flags = int(
            w.boundary
            or w.decision_limit
            or s["clips"]
            or not s["stop_ok"]
            or speed >= 0.03
            or rate >= 0.06
            or heading.max() > 1.3
            or abs(body[:, 5]).max() > 1.3
        )
        r = dict(
            version=name,
            case=i,
            label=label,
            mu=mu,
            frequency=FREQ[SOURCES[name]],
            rate=c["rate"],
            n=c["n"],
            phase=c["phase_index"],
            history=c["history"],
            gap=c["gap"],
            source=sha256(raw.tobytes()).hexdigest(),
            original_sha=base["physical_sha"],
            physical_sha=sha256(body.tobytes()).hexdigest(),
            mit=sha256(tr["mit"].tobytes()).hexdigest(),
            unchanged=unaffected(name, c),
            main_clock=clocks[0, 0],
            slow_clock=clocks[0, 2],
            offset=clocks[0, 1],
            **diag,
            at100=diag["at_zero"] + diag["first100"],
            outside=int(abs(diag["error"]) > 2),
            old_error=base["error"],
            xy=np.max(np.linalg.norm(pos - pos[0], axis=1)),
            speed=speed,
            omega=rate,
            wheel_peak=abs(tr["mit"][:, 12:, 1]).max(),
            wheel=w.decision_limit,
            pre=w.boundary,
            clips=s["clips"],
            settled=int(s["stop_ok"]),
            max_wz=abs(body[:, 5]).max(),
            max_heading=heading.max(),
            issue=int(bool(flags)),
        )
    audit(r, name, index)
    return r, record


def trial(job):
    return run(job)[0]


def audit(row, name, index):
    i, k, m, c, ref = item(index)
    check(
        name in SOURCES
        and row["version"] == name
        and int(row["case"]) == i
        and row["mu"] == m
        and row["label"] == k
        and float(row["frequency"]) == FREQ[SOURCES[name]]
        and int(row["unchanged"]) == unaffected(name, c),
        "episode mismatch",
    )
    check(
        all(
            str(row[f]) == str(ref[f]) for f in ("rate", "history", "gap", "phase", "n")
        )
        and row["source"] == sha256(contract.source(c).tobytes()).hexdigest()
        and row["original_sha"] == ref["physical_sha"]
        and same(row["old_error"], ref["error"]),
        "request changed",
    )
    for f in ("physical_sha", "mit"):
        fingerprint(row[f])
    if int(row["unchanged"]):
        check(
            row["physical_sha"] == ref["physical_sha"]
            and same(row["error"], ref["error"]),
            "unmodified replay changed",
        )
    err = float(row["error"])
    check(
        same(row["goal"], ref["goal"])
        and same(float(row["final"]) - float(row["goal"]), err)
        and same(float(row["at_zero"]) + float(row["first100"]), row["at100"])
        and same(float(row["at100"]) + float(row["later"]), err)
        and int(row["outside"]) == int(abs(err) > 2),
        "stop error",
    )
    fields = "speed omega max_wz max_heading wheel_peak xy main_clock slow_clock offset".split()
    check(np.isfinite([float(row[x]) for x in fields]).all(), "nonfinite")
    failed = (
        any(int(row[f]) for f in ("wheel", "pre", "clips"))
        or int(row["settled"]) != 1
        or float(row["speed"]) >= 0.03
        or float(row["omega"]) >= 0.06
        or max(float(row["max_wz"]), float(row["max_heading"])) > 1.3
    )
    check(
        int(row["issue"]) == int(failed)
        and bool(int(row["wheel"])) == (float(row["wheel_peak"]) >= 15),
        "incorrect failure flag",
    )


def batches():
    for i in range(0, len(grid()), BATCH):
        for name in SOURCES:
            yield name, f"{name}_{i:05d}.csv", range(i, min(len(grid()), i + BATCH))


def saved():
    start(HERE, plan(), True)
    names = {f for _, f, _ in batches()}
    check(
        {p.name for p in HERE.glob("*.csv")} == names and not list(HERE.glob("*.part")),
        "incomplete comparison",
    )
    data = []
    for name, f, indices in batches():
        block = rows(HERE / f)
        for r, index in zip(block, indices, strict=True):
            audit(r, name, index)
        data.extend(block)
    return data


def execute(workers, resume=False):
    spec = plan()
    start(HERE, spec, resume)
    baseline()
    with ProcessPoolExecutor(workers) as pool:
        for name, f, indices in batches():
            path = HERE / f
            if path.exists():
                for row, index in zip(rows(path), indices, strict=True):
                    audit(row, name, index)
                continue
            data = list(pool.map(trial, ((name, i) for i in indices)))
            dest = path.with_suffix(".part")
            tl.table(dest, data)
            for r, i in zip(rows(dest), indices, strict=True):
                audit(r, name, i)
            check(not path.exists(), "refusing to overwrite")
            dest.rename(path)
            print(
                name,
                indices.stop,
                sum(r["issue"] for r in data),
                sum(r["outside"] for r in data),
                flush=True,
            )
    check(spec == plan(), "inputs changed")


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    opts = cli.add_mutually_exclusive_group(required=True)
    opts.add_argument("--check", action="store_true")
    opts.add_argument("--workers", type=int, choices=range(1, 31))
    cli.add_argument("--resume", action="store_true")
    opt = cli.parse_args()
    if opt.workers:
        execute(opt.workers, opt.resume)
    data = saved()
    print(
        json.dumps(
            dict(
                trials=len(data),
                unchanged=sum(int(r["unchanged"]) for r in data),
                issues=sum(int(r["issue"]) for r in data),
            )
        )
    )
