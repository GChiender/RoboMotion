"""Post hoc temporal interventions on one preselected development input in MuJoCo."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
from audit import check_same, save, norm
from brake_blocks import marginal, permute
from queue_series import start
from measure import tl
from review import ROOT, BASE, rows, check, close, fingerprint
from solver_crossover import (
    closed,
    playback,
    archive,
    digest,
    grid,
    FACTORS,
    SCORES,
    CELLS,
    CONDITIONS,
    flag,
    read,
    plan,
)

NAMES = ("prefix", "slowdown", "first100", "tail", "solver")
WHERE = BASE / "cross_sections"
REPORT = BASE / "sections_report"
CORNERS = dict(zip((0, 16, 15, 31), CELLS, strict=True))


def settings():
    return [(155, label, mu) for label in CONDITIONS for mu in grid.SURFACES]


def bounds(T):
    check(type(T) is int and T > 93, "insufficient tape")
    return 0, T - 93, T - 75, T - 70, T


def mix(t, mask):
    check(type(mask) is int and 0 <= mask < 32, "mask out of range")
    a, b = t[1], t[4]
    T = len(a["mit"])
    frame = (T, 16, 6)
    times = bounds(T)
    check(
        all(r[k].shape == frame for r in (a, b) for k in ("mit", "active"))
        and len(a["accepted"]) == 93
        and len(a["seq"]) + 65 == T
        and all(np.array_equal(a[k], b[k]) for k in ("accepted", "seq")),
        "tape mismatch",
    )
    bits = mask & 15
    if bits in (0, 15):
        return b if bits else a
    # playback needs shape templates only for positions/velocities. No measured state is injected.
    out = {k: a[k] for k in ("accepted", "seq", "qpos", "qvel") if k in a}
    for key in ("mit", "active"):
        out[key] = np.concatenate(
            [
                (b if bits & (1 << i) else a)[key][lo:hi]
                for i, (lo, hi) in enumerate(zip(times[:-1], times[1:], strict=True))
            ]
        )
    return out


def changes(a):
    y = np.asarray(a, dtype=float)
    m = marginal(y)
    close(m[0], permute(y), "order check")
    close(m[0].sum(), y[31] - y[0], "section closure")
    return m


def attribution(a):
    p, lo, hi = changes(a)
    r = dict(delta=a[31] - a[0], owner=NAMES[int(np.argmax(abs(p)))])
    for j, k in enumerate(NAMES):
        r[k] = p[j]
        r[k + "_min"] = lo[j]
        r[k + "_max"] = hi[j]
        r[k + "_mixed"] = int(lo[j] < 0 < hi[j])
    return r


def no_future(data):
    check([int(r["mask"]) for r in data] == list(range(32)), "missing mask")
    for i, r in enumerate(data):
        check(
            r["zero_sha"] == data[i & 19]["zero_sha"]
            and r["at100_sha"] == data[i & 23]["at100_sha"],
            "late command changed the past",
        )


def receipt():
    return dict(
        parent=plan(),
        files={
            f: sha256((ROOT / f).read_bytes()).hexdigest()
            for f in ("cross_sections.py", "第155号制动分段计划.md", "brake_blocks.py")
        },
        settings=[list(j) for j in settings()],
    )


def target(job):
    i, label, mu = job
    return WHERE / f"{i}_{label}_{mu}.csv"


def verify(data, job, ref=None):
    no_future(data)
    parent = archive()[1][job]
    for i, r in enumerate(data):
        check(
            (int(r["case"]), r["label"], r["mu"]) == job
            and int(r["factor"]) == (4 if i & 16 else 1),
            "job mismatch",
        )
        check(flag(r) == int(r["issue"]), "changed issue")
        close(float(r["goal"]), float(parent["goal"]), "target changed")
        for name in ("mit_sha", "physical", "applied", "at100_sha", "zero_sha"):
            fingerprint(r[name])
        for name in ("mit_sha", "applied"):
            check(data[i & 15][name] == r[name], "same tape applied differently")
        if i in (0, 31):
            check(
                r["physical"] == archive()[int(r["factor"])][job]["physical_sha"]
                and not int(r["issue"]),
                "corner changed",
            )
        if ref is not None and i in CORNERS:
            tag = CORNERS[i]
            check(r["mit_sha"] == ref["mit_" + tag[0]], "MIT mismatch")
            fields = {k[3:]: v for k, v in ref.items() if k.startswith(tag + "_")}
            check(
                fields and all(str(r[k]) == str(v) for k, v in fields.items()),
                "cross check " + tag,
            )
    out = []
    for stage, unused in zip(
        SCORES, (("first100", "tail"), ("tail",), ()), strict=True
    ):
        a = np.array([float(r[stage]) for r in data])
        values = attribution(a)
        for k in unused:
            check(values[k + "_min"] == values[k + "_max"] == 0, "future score changed")
        out.append(
            dict(
                case=job[0],
                label=job[1],
                mu=job[2],
                stage=stage,
                y11=a[0],
                y44=a[31],
                **values,
            )
        )
    return out


def run(job):
    path = target(job)
    if not path.exists():
        ts = {f: closed(job, f) for f in FACTORS}
        data = []
        for mask in range(32):
            tr = mix(ts, mask)
            f = 4 if mask & 16 else 1
            a, body = playback(job, f, tr, mask in (0, 31))
            _, _, zero, at100, _ = bounds(len(tr["mit"]))
            data.append(
                dict(
                    case=job[0],
                    label=job[1],
                    mu=job[2],
                    mask=mask,
                    factor=f,
                    mit_sha=digest(tr["mit"]),
                    zero_sha=digest(body[: zero * 40]),
                    at100_sha=digest(body[: at100 * 40]),
                    **a,
                )
            )
        verify(data, job)
        tmp = path.with_suffix(".part")
        tl.table(tmp, data)
        verify(rows(tmp), job)
        check(not path.exists(), "duplicate batch")
        tmp.rename(path)
    data = rows(path)
    end = verify(data, job)[-1]
    return job, end["owner"], float(end["delta"]), sum(int(r["issue"]) for r in data)


def finalize(write):
    start(WHERE, receipt(), True)
    check(
        set(WHERE.iterdir())
        == {WHERE / "selection.json", *(target(j) for j in settings())},
        "batch coverage",
    )
    lookup = {
        (int(r["case"]), r["label"], r["mu"]): r
        for r in read()
        if int(r["case"]) == 155
    }
    check(set(lookup) == set(settings()), "parent coverage")
    results = []
    flags = []
    for j in settings():
        data = rows(target(j))
        results.extend(verify(data, j, lookup[j]))
        flags.extend(
            dict(
                case=r["case"],
                label=r["label"],
                mu=r["mu"],
                mask=r["mask"],
                **{
                    k: r[k]
                    for k in (
                        "issue",
                        "clips",
                        "speed",
                        "omega",
                        "gyro",
                        "heading",
                        "wheel",
                    )
                },
            )
            for r in data
        )
    by_stage = []
    for k in SCORES:
        d = [r for r in results if r["stage"] == k]
        for name in NAMES:
            by_stage.append(
                dict(
                    stage=k,
                    component=name,
                    largest=sum(r["owner"] == name for r in d),
                    mixed=sum(r[name + "_mixed"] for r in d),
                    mean_abs=np.mean([abs(r[name]) for r in d]),
                    max_abs=max(abs(r[name]) for r in d),
                )
            )
    meta = dict(
        inputs=len(settings()),
        masks=len(flags),
        matched=4 * len(settings()),
        issues=sum(int(r["issue"]) for r in flags),
        training=False,
        hardware=False,
        holdout_read=False,
    )
    tables = dict(effects=results, summary=by_stage, flags=flags)
    if write:
        save(REPORT, meta, tables)
    with TemporaryDirectory() as tmp:
        d = Path(tmp) / "check"
        save(d, meta, tables)
        check_same(REPORT, d)
    print(json.dumps(norm(meta)))


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--workers", type=int, choices=range(1, 25))
    op.add_argument("--write", action="store_true")
    op.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers:
        identity = receipt()
        start(WHERE, identity, args.resume)
        archive()
        with ProcessPoolExecutor(args.workers) as pool:
            for item in pool.map(run, settings()):
                print(item, flush=True)
        check(identity == receipt(), "source changed")
    else:
        finalize(args.write)
