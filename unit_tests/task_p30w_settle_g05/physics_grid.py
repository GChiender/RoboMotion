"""Resolution check. Hold each servo torque for 0.5 ms independently of the inner solver step."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from itertools import product
from unittest.mock import patch
import json
import numpy as np
import mujoco as mj

from brake_mirror import (
    baseline,
    contract,
    bind,
    Observed,
    plan,
    SURFACES,
    CONDITIONS,
    delayed,
)
from mid_times import reconstruct, yaw_radians
from queue_series import start, blocks
from measure import tl
from review import ROOT, BASE, check, close, fingerprint, rows

DEST = BASE / "inner_solver"
OUTER = 0.0005
FACTORS = (1, 2, 4, 8)
ENDS = ("nominal", "all_4ms")
ORIGINAL = mj.mj_step


def confirm(m):
    check(
        m.opt.timestep == OUTER
        and m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
        and m.opt.disableflags == 0
        and m.opt.enableflags == 0
        and m.nplugin == 0
        and m.nu == 16
        and m.nv == 22,
        "model options or servo period",
    )
    tau = np.concatenate(
        [
            getattr(m, field)[:, 0]
            for field in (
                "geom_solref",
                "jnt_solref",
                "pair_solref",
                "eq_solref",
                "dof_solref",
            )
        ]
    )
    check(
        np.isfinite(tau).all() and np.min(tau) > 2 * OUTER,
        "resolution-dependent solref bound",
    )
    return float(np.min(tau))


@contextmanager
def refine(factor):
    check(
        type(factor) is int
        and factor in FACTORS
        and mj.mj_step is ORIGINAL
        and mj.get_mjcb_control() is None,
        "invalid solver division, controller callback or nested use",
    )
    info = dict(calls=0, inner=0, worlds=0)
    stages = {}

    def advance(m, d):
        if id(m) not in stages:
            tau = confirm(m)
            info["min_solref"] = min(info.get("min_solref", tau), tau)
            stages[id(m)] = m
            info["worlds"] += 1
        dt = m.opt.timestep
        if dt != OUTER:
            raise ValueError("outer dt changed")
        try:
            m.opt.timestep = dt / factor
            ORIGINAL(m, d, nstep=factor)
        finally:
            m.opt.timestep = dt
        info["calls"] += 1
        info["inner"] += factor

    with patch.object(mj, "mj_step", advance):
        yield info


@lru_cache(None)
def grid():
    return tuple(
        (f, i, label, m)
        for f in FACTORS
        for label, i, m in product(
            ENDS if f in (1, 8) else CONDITIONS, range(200), SURFACES
        )
    )


@lru_cache(None)
def domains():
    jobs = frozenset(grid())
    check(len(jobs) == len(grid()) == 12000, "grid")
    return jobs


def recipe():
    spec = plan()
    extra = ("physics_grid.py", "物理积分步长复核计划.md")
    return dict(
        parent=spec,
        version=mj.__version__,
        dt=OUTER,
        inputs=sha256(repr(grid()).encode()).hexdigest(),
        files={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in extra},
    )


def episode(job):
    check(job in domains(), "unregistered condition")
    factor, i, label, mu = job
    previous = baseline()[str(i), label, mu]
    c = contract.PLAN[i]
    raw = contract.source(c)
    target = contract.rep.plan(c)[0]
    Observed.frames = 65 + len(target)
    Observed.taps = []
    with refine(factor) as info, bind():
        contract.design.World = delayed(Observed, label)
        score, tr = contract.run_ref(target, c, float(mu), False)
        (w,) = Observed.taps
        check(
            info["calls"] == w.tick == 40 * Observed.frames
            and info["worlds"] == 1
            and score["steps"] == Observed.frames
            and score["active"] == 18
            and score["width"] == 271
            and score["limits"] == w.decision_limit
            and w.model.opt.timestep == OUTER
            and abs(w.data.time - OUTER * w.tick) < 1e-7,
            "controller timing",
        )
        raw_ref = np.r_[np.zeros(65), contract.shape(raw)]
        close(w.refs[:, 0], raw_ref, "command changed")
        close(w.refs[:, 1], raw_ref, "receipt changed")
        d = w.samples
        check(d.shape == (w.tick, 10) and np.isfinite(d).all(), "body measurements")
        qw, x, y, z = d[:, 6:].T
        gy, gz = -2 * (x * qw + y * z), 2 * (x * x + y * y) - 1
        check(np.max(gz) < -0.65, "invalid tilt")
        heading = np.abs((gy * d[:, 4] + gz * d[:, 5]) / (gy**2 + gz**2))
        peak_wz = abs(d[:, 5]).max()
        tail_v, tail_w = (
            np.linalg.norm(q, axis=1).max() for q in np.split(d[-1000:, :6], 2, axis=1)
        )
        a = dict(
            body=d[-93 * 40 - 1 :: 10].copy(),
            accepted=w.refs[-93:, 1].copy(),
            clocks=tr["clocks"][-94:].copy(),
        )
        check(
            a["body"].shape == (373, 10)
            and np.array_equal(a["body"][::4, 6:], tr["qpos"][-94:, 3:7]),
            "pose alignment",
        )
        obs = reconstruct(yaw_radians(a)[::4], a["accepted"])
        close(
            [obs["goal"], obs["final"], obs["error"]],
            [score["area_deg"], score["final_deg"], score["error_deg"]],
            "independent stop angle",
        )
        issue = bool(
            w.boundary
            or w.decision_limit
            or score["clips"]
            or not score["stop_ok"]
            or tail_v >= 0.03
            or tail_w >= 0.06
            or peak_wz > 1.3
            or heading.max() > 1.3
        )
        pos = tr["qpos"][-94:, :2]
        r = dict(
            factor=factor,
            step_ms=1000 * OUTER / factor,
            case=i,
            label=label,
            mu=mu,
            rate=c["rate"],
            phase=c["phase_index"],
            n=c["n"],
            history=c["history"],
            gap=c["gap"],
            **info,
            source=sha256(raw.tobytes()).hexdigest(),
            old_sha=previous["physical_sha"],
            physical_sha=sha256(d.tobytes()).hexdigest(),
            mit=sha256(tr["mit"].tobytes()).hexdigest(),
            old_error=previous["error"],
            **obs,
            at100=obs["at_zero"] + obs["first100"],
            outside=int(abs(obs["error"]) > 2),
            wheel=w.decision_limit,
            pre=w.boundary,
            clips=score["clips"],
            settled=int(score["stop_ok"]),
            max_wz=peak_wz,
            max_heading=heading.max(),
            wheel_peak=abs(tr["mit"][:, 12:, 1]).max(),
            xy=np.linalg.norm(pos - pos[0], axis=1).max(),
            speed=tail_v,
            omega=tail_w,
            issue=int(issue),
        )
    check_row(r, job)
    return r, a


def trial(job):
    return episode(job)[0]


def check_row(r, job):
    check(job in domains(), "unknown input")
    factor, i, label, mu = job
    c = contract.PLAN[i]
    raw = contract.source(c)
    base = baseline()[str(i), label, mu]
    check(
        (int(r["factor"]), int(r["case"]), r["label"], str(r["mu"])) == job
        and int(r["calls"]) == 40 * (len(raw) + 65)
        and int(r["inner"]) == int(r["calls"]) * factor
        and int(r["worlds"]) == 1
        and float(r["step_ms"]) == OUTER * 1000 / factor
        and float(r["min_solref"]) > 2 * OUTER,
        "step count or condition",
    )
    check(
        r["source"] == sha256(raw.tobytes()).hexdigest()
        and base["physical_sha"] == r["old_sha"]
        and all(
            str(r[k]) == str(base[k]) for k in ("rate", "phase", "history", "gap", "n")
        ),
        "reference",
    )
    for field in ("physical_sha", "mit"):
        fingerprint(r[field])
    err = float(r["error"])
    close(
        [
            float(r["final"]) - float(r["goal"]),
            float(r["at100"]) + float(r["later"]),
            float(r["at_zero"]) + float(r["first100"]),
            float(r["goal"]),
            float(r["old_error"]),
        ],
        [err, err, float(r["at100"]), float(base["goal"]), float(base["error"])],
        "midpoint or late score",
    )
    if factor == 1:
        check(
            r["physical_sha"] == r["old_sha"]
            and abs(err - float(base["error"])) < 2e-10,
            "identity run",
        )
    check(
        np.isfinite(
            [
                float(r[f])
                for f in (
                    "max_heading",
                    "max_wz",
                    "wheel_peak",
                    "speed",
                    "omega",
                    "xy",
                    "min_solref",
                )
            ]
        ).all(),
        "nonfinite",
    )
    flag = (
        any(int(r[f]) for f in ("wheel", "pre", "clips"))
        or not int(r["settled"])
        or float(r["speed"]) >= 0.03
        or float(r["omega"]) >= 0.06
        or max(float(r["max_wz"]), float(r["max_heading"])) > 1.3
    )
    check(
        int(r["issue"]) == int(flag)
        and int(r["outside"]) == int(abs(err) > 2)
        and bool(int(r["wheel"])) == (float(r["wheel_peak"]) >= 15),
        "flags",
    )


def read():
    start(DEST, recipe(), True)
    check(
        set(DEST.glob("*.csv")) == {DEST / f for f, _ in blocks(grid())}
        and not list(DEST.glob("*.part")),
        "incomplete resolution run",
    )
    data = []
    for f, part in blocks(grid()):
        a = rows(DEST / f)
        for r, job in zip(a, part, strict=True):
            check_row(r, job)
        data.extend(a)
    return data


def collect(workers, resume, stop):
    spec = recipe()
    start(DEST, spec, resume)
    baseline()
    domains()
    with ProcessPoolExecutor(workers) as pool:
        for f, part in blocks(grid()):
            if part[0][0] > stop:
                return False
            path = DEST / f
            if path.is_file():
                for r, job in zip(rows(path), part, strict=True):
                    check_row(r, job)
                continue
            tmp = path.with_suffix(".part")
            records = list(pool.map(trial, part))
            tl.table(tmp, records)
            for r, job in zip(rows(tmp), part, strict=True):
                check_row(r, job)
            check(not path.exists(), "block already written")
            tmp.rename(path)
            print(
                f,
                part[0][0],
                sum(r["issue"] for r in records),
                sum(r["outside"] for r in records),
                flush=True,
            )
    check(spec == recipe(), "input changed")
    return True


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--workers", type=int, choices=range(1, 31))
    group.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--through", type=int, choices=FACTORS, default=8)
    args = p.parse_args()
    if not args.workers or collect(args.workers, args.resume, args.through):
        a = read()
        print(
            json.dumps(
                dict(
                    count=len(a),
                    physics_steps=sum(int(x["inner"]) for x in a),
                    flags=sum(int(x["issue"]) for x in a),
                )
            )
        )
