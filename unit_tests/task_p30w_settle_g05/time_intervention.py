"""Repeat the existing eight segmented delays. Only the reported outcome windows change."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from itertools import product
import numpy as np
from review import BASE, rows, check, close, load_trace
from segment_delay import BITS, NAMES, contribution
from heading_repeat import verify_row
import segment_delay as sg
from mid_times import reconstruct
from mid_map import SURFACES
from measure import tl
from experiment_audit import compare_saved

HERE = BASE / "time_intervention"
SEG = BASE / "segments"
COLS = ("zero", "100", "later")


def inputs():
    measurements = rows(SEG / "measurements.csv")
    ref = rows(SEG / "contrasts.csv")
    check(len(ref) == 600 and len(measurements) == 4800, "incomplete study")
    out = []
    for i, (job, baseline) in enumerate(zip(sg.schedule(), ref, strict=True)):
        raw = measurements[8 * i : 8 * i + 8]
        check([r["bits"] for r in raw] == BITS, "wrong order")
        case, mu = int(baseline["case"]), float(baseline["mu"])
        check(
            all((int(r["case"]), float(r["mu"])) == (case, mu) for r in [*job, *raw]),
            "foreign trial",
        )
        out.append((case, mu, job, raw, baseline))
    check({j[:2] for j in out} == set(product(range(200), SURFACES)), "case coverage")
    return out


def observe(j):
    case, mu, job, raw, _ = j
    orig = sg.advance
    branch = []

    def read(w, seq, warm=0):
        result = orig(w, seq, warm)
        body, y, _ = result
        if warm == 0:
            a, x, g, b = body[39::40, 6:].T
            ref = np.arctan2(2 * (a * b + x * g), 1 - 2 * (g * g + b * b))
            close(ref[:-1], y[1:], "incorrect timestamp")
            if len(seq) == 18:
                active = np.r_[y, ref[-1]]
                branch.append(active)
            else:
                check(len(seq) == 75, "unexpected tail")
                active = branch[-1][:19]
                close(active[-1], y[0], "reset at zero")
                track = np.r_[active[:18], y, ref[-1]]
                if len(branch[-1]) == 19:
                    branch[-1] = track
                else:
                    branch.append(track)
        return result

    with patch.object(sg, "advance", read):
        repeated = sg.segments(job)
    for new, old in zip(repeated, raw, strict=True):
        verify_row(old, new)
    angle = np.stack(branch)
    return dict(
        case=np.array(case),
        mu=np.array(mu),
        yaw=angle,
        physical=np.array([x["physical_sha"] for x in repeated]),
        yaw_sha=np.array(sha256(angle.tobytes()).hexdigest()),
    )


def audit(j, z):
    case, mu, _, raw, _ = j
    angle = z["yaw"]
    check(
        (int(z["case"]), float(z["mu"])) == (case, mu)
        and angle.shape == (8, 94)
        and sha256(angle.tobytes()).hexdigest() == str(z["yaw_sha"]),
        "trace integrity",
    )
    check(z["physical"].tolist() == [r["physical_sha"] for r in raw], "branch mismatch")
    seq = sg.contract.rep.plan(sg.contract.PLAN[case])[0]
    check(
        np.array_equal(
            sg.contract.shape(sg.contract.source(sg.contract.PLAN[case])), seq
        ),
        "different request",
    )
    u = seq[-93:]
    results = {}
    for y, r in zip(angle, raw, strict=True):
        parts = reconstruct(y, u)
        close(
            [parts["goal"] + parts["at_zero"], parts["coast"], parts["error"]],
            [float(r[k]) for k in ("angle_at_zero_deg", "coast_deg", "error_deg")],
            "previous score",
        )
        check(int(r["issue"]) == 0, "unsafe branch")
        results[r["bits"]] = np.array(
            [parts["at_zero"], parts["first100"], parts["later"]]
        )
    for k in range(0, 8, 2):
        check(np.array_equal(angle[k, :19], angle[k + 1, :19]), "tail altered past")
    return results


def allocate(v):
    check(
        set(v) == set(BITS) and np.isfinite(list(v.values())).all(), "invalid contrast"
    )
    out = np.zeros(3)
    for i in range(3):
        for k in BITS:
            if k[i] == "0":
                alt = k[:i] + "1" + k[i + 1 :]
                out[i] += (1 / 6 if k.count("1") == 1 else 1 / 3) * (v[alt] - v[k])
    close(out, contribution(v), "not permutation average")
    return out


def contrast(j, v):
    case, mu, _, _, ref = j
    a = np.array([allocate({b: x[i] for b, x in v.items()}) for i in range(3)]).T
    close(a.sum(axis=1), [float(ref["part_" + k]) for k in NAMES], "rows")
    d = v["111"] - v["000"]
    close(a.sum(axis=0), d, "columns")
    check(a[2, 0] == 0.0, "post-zero intervention altered history")
    close(a.sum(), float(ref["full"]), "total")
    late = d[1] + d[2]
    return dict(
        case=case,
        mu=mu,
        history=ref["history"],
        gap=int(ref["gap"]),
        rate=float(ref["rate"]),
        major=ref["largest"],
        full=float(ref["full"]),
        after_larger=int(abs(late) > abs(d[0])),
        largest_time=COLS[int(np.argmax(abs(d)))],
        zero=d[0],
        first100=d[1],
        later=d[2],
        after=late,
        **{
            k + "_" + t: a[i, h]
            for i, k in enumerate(NAMES)
            for h, t in enumerate(COLS)
        },
    )


def filename(j):
    return HERE / f"paired_{j[0]:03d}_{j[1]}.npz"


def run(j):
    f = filename(j)
    if not f.exists():
        z = observe(j)
        contrast(j, audit(j, z))
        tmp = f.with_suffix(".part")
        with tmp.open("xb") as h:
            np.savez_compressed(h, **z)
        check(not f.exists(), "collision")
        tmp.rename(f)
    return contrast(j, audit(j, load_trace(f)))["full"]


def identity(jobs):
    return sha256(
        (
            repr(jobs) + Path(__file__).read_text() + Path(sg.__file__).read_text()
        ).encode()
    ).hexdigest()


def review(write=False):
    a = inputs()
    check(
        (HERE / "identity.txt").read_text() == identity(a)
        and not list(HERE.glob("*.part"))
        and set(HERE.glob("*.npz")) == {filename(j) for j in a},
        "missing condition",
    )
    raw = []
    matrix = []
    for j in a:
        d = audit(j, load_trace(filename(j)))
        matrix.append(contrast(j, d))
        for k, v in d.items():
            raw.append(
                dict(
                    case=j[0],
                    mu=j[1],
                    bits=k,
                    at_zero=v[0],
                    first100=v[1],
                    later=v[2],
                    error=sum(v),
                )
            )
    for key, table in (("windows", raw), ("matrix", matrix)):
        f = HERE / (key + ".csv")
        if write:
            tl.table(f, table)
        compare_saved(f, table)
    n = sum(r["after_larger"] for r in matrix)
    h = sum(r["after_larger"] and r["major"] == "history" for r in matrix)
    check((n, h) == (479, 386), "historical cross-check")
    return dict(
        groups=len(a),
        branches=len(raw),
        motion_later=n,
        history_major_and_later=h,
        largest_column={k: sum(r["largest_time"] == k for r in matrix) for k in COLS},
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    g.add_argument("--workers", type=int, choices=range(1, 31))
    p.add_argument("--resume", action="store_true")
    opt = p.parse_args()
    if not opt.workers:
        print(review(opt.write))
    else:
        a = inputs()
        HERE.mkdir(exist_ok=opt.resume)
        stamp = HERE / "identity.txt"
        if not opt.resume:
            with stamp.open("x") as f:
                f.write(identity(a))
        check(stamp.read_text() == identity(a), "different study")
        with ProcessPoolExecutor(opt.workers) as pool:
            for k, result in enumerate(pool.map(run, a), 1):
                if k % 25 == 0:
                    print(k, "of", len(a), flush=True)
