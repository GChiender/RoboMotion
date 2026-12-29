"""In-process only. Cross two previously verified MIT sequences with two solver timesteps."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import json

import numpy as np
import physics_grid as grid
from preflight import World, Observed, contract, bind
from delay_check import CONDITIONS, delayed, delays
from mid_times import reconstruct, yaw_radians
from driver_witness import rates
from queue_series import start, blocks
from measure import tl
from review import ROOT, BASE, check, close, fingerprint, rows


STORE = BASE / "solver_cross"
FACTORS = (1, 4)
SCORES = ("at_zero", "at100", "error")
CELLS = ("11", "14", "41", "44")


def partition(y11, y14, y41, y44):
    check(np.isfinite([y11, y14, y41, y44]).all(), "incomplete 2x2")
    a, b = y14 - y11, y44 - y41
    p = (a + b) / 2
    u = ((y41 - y11) + (y44 - y14)) / 2
    close(p + u, y44 - y11, "paired contributions")
    return dict(delta=y44 - y11, physics=p, command=u, interaction=b - a)


class Clocked:
    """Read a closed-loop MIT trace in memory. Kept inside MuJoCo, no I/O."""

    names = World.names

    def __init__(self, commands):
        check(
            commands.ndim == 3
            and commands.shape[1:] == (16, 6)
            and len(commands) > 65
            and np.isfinite(commands).all(),
            "invalid tape",
        )
        self.frames = commands
        self.reset()

    def reset(self):
        self.t = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        check(
            self.t < len(self.frames) and mode == ("stand" if self.t < 65 else "walk"),
            "wrong playback tick",
        )
        row = self.frames[self.t]
        self.t += 1
        return row


def delivery(u, initial, ticks):
    """Independent check of all 16 active commands, including within-frame queue transitions."""
    check(
        u.shape[1:] == (16, 6)
        and len(u) > 0
        and initial.shape == (16, 6)
        and ticks.shape == (16,)
        and np.issubdtype(ticks.dtype, np.integer)
        and ((0 <= ticks) & (ticks <= 40)).all(),
        "queue shape or delay",
    )
    prior = np.concatenate([initial[None], u[:-1]])
    return np.where(
        np.arange(40)[None, :, None, None] < ticks[None, None, :, None],
        prior[:, None],
        u[:, None],
    )


def release_score(body, accepted):
    check(
        body.ndim == 2
        and body.shape[1] == 10
        and len(body) >= 93 * 40 + 1
        and accepted.shape == (93,)
        and np.all(abs(accepted[:18]) > 0)
        and np.all(np.sign(accepted[:18]) == np.sign(accepted[0]))
        and not accepted[18:].any(),
        "wrong terminal window",
    )
    y = yaw_radians({"body": body[-93 * 40 - 1 :: 40]})
    v = reconstruct(y, accepted)
    return dict(
        goal=v["goal"],
        at_zero=v["at_zero"],
        at100=v["at_zero"] + v["first100"],
        error=v["error"],
    )


@lru_cache(None)
def jobs():
    return tuple(product(range(200), CONDITIONS, grid.SURFACES))


def digest(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


@lru_cache(None)
def archive():
    ref = grid.baseline()
    old = {(int(i), q, m): v for (i, q, m), v in ref.items()}
    data = [r for r in grid.read() if int(r["factor"]) == 4]
    new = {(int(r["case"]), r["label"], r["mu"]): r for r in data}
    check(
        set(old) == set(new) == set(jobs()) and len(data) == 4800,
        "previous grids incomplete",
    )
    return {1: old, 4: new}


def plan():
    src = [
        ROOT / f
        for f in (
            "solver_crossover.py",
            "制动指令与积分交叉计划.md",
            "preflight.py",
            "delay_check.py",
            "driver_witness.py",
        )
    ]
    src.extend(
        [
            Path(contract.__file__),
            BASE / "mid_times/profiles.csv",
            grid.DEST / "selection.json",
            *sorted(grid.DEST.glob("data_*.csv")),
        ]
    )
    return dict(
        parent=grid.recipe(),
        data={f.name: sha256(f.read_bytes()).hexdigest() for f in src},
        jobs=sha256(repr(jobs()).encode()).hexdigest(),
    )


def closed(job, f):
    i, label, mu = job
    c = contract.PLAN[i]
    event = archive()[f][job]
    seq = contract.rep.plan(c)[0]
    Observed.frames = len(seq) + 65
    Observed.taps = []
    with grid.refine(f) as count, bind():
        contract.design.World = delayed(Observed, label)
        score, tr = contract.run_ref(seq, c, float(mu), False)
        (w,) = Observed.taps
        u = w.samples
        expected = np.r_[np.zeros(65), contract.shape(contract.source(c))]
        check(
            count["worlds"] == 1
            and count["calls"] == 40 * len(expected)
            and count["inner"] == f * count["calls"]
            and count["min_solref"] > 0.001
            and digest(u) == event["physical_sha"]
            and not (score["clips"] or w.boundary or w.decision_limit)
            and score["stop_ok"]
            and np.allclose(w.refs[:, 0], expected, rtol=0, atol=1e-14)
            and np.allclose(w.refs[:, 1], expected, rtol=0, atol=1e-14),
            "closed loop changed",
        )
        if f == 4:
            check(digest(tr["mit"]) == event["mit"], "different MIT reference")
        a = release_score(u, expected[-93:])
        close([a[k] for k in a], [float(event[k]) for k in a], "archived trajectory")
        tr.update(body=u, accepted=expected[-93:], seq=seq)
        return tr


def playback(job, f, tr, identity):
    i, label, mu = job
    tape = Clocked(tr["mit"])
    world = contract.design.cd.physical(
        delayed(World, label)(controller=tape), float(mu)
    )
    T = len(tape.frames)
    initial = world.active.copy()
    body = np.empty((40 * T, 10))
    active = np.empty((40 * T, 16, 6))
    qpos = np.empty_like(tr["qpos"])
    qvel = np.empty_like(tr["qvel"])

    def sample(m, d):
        j = world.tick - 1
        body[j, :6] = d.qvel[:6]
        body[j, 6:] = d.qpos[3:7]
        active[j] = world.active

    world.contact_callback = sample
    with grid.refine(f) as count:
        for t in range(T):
            cmd = contract.design.ZERO if t < 65 else (0.0, 0.0, tr["seq"][t - 65])
            u = world.step(cmd, "stand" if t < 65 else "walk")
            check(np.array_equal(u, tape.frames[t]), "replay delivery")
            qpos[t] = world.data.qpos
            qvel[t] = world.data.qvel
    check(
        world.tick == count["calls"] == 40 * T
        and count["inner"] == 40 * T * f
        and count["worlds"] == 1
        and count["min_solref"] > 0.001
        and tape.t == T
        and world.model.opt.timestep == 0.0005
        and abs(world.data.time - 0.02 * T) < 1e-7,
        "physical clock",
    )
    seen = active.reshape(T, 40, 16, 6)
    expected = delivery(tape.frames, initial, np.rint(2 * delays(label)).astype(int))
    check(
        np.array_equal(seen, expected) and np.array_equal(seen[:, -1], tr["active"]),
        "applied commands changed",
    )
    if identity:
        check(
            all(
                np.array_equal(arr, tr[key])
                for key, arr in (("body", body), ("qpos", qpos), ("qvel", qvel))
            )
            and np.array_equal(world.saturation, tr["sat"][-1]),
            "same-step raw replay",
        )
    a = release_score(body, tr["accepted"])
    tail_v, tail_w = [
        np.linalg.norm(x, axis=1).max() for x in np.split(body[-1000:, :6], 2, axis=1)
    ]
    peak_z = max(abs(body[:, 5]))
    heading = max(abs(rates({"body": body})))
    wheel = abs(tape.frames[:, 12:, 1]).max()
    record = dict(
        **a,
        physical=digest(body),
        applied=digest(active),
        clips=int(world.saturation.sum()),
        speed=tail_v,
        omega=tail_w,
        gyro=peak_z,
        heading=heading,
        wheel=wheel,
    )
    record["issue"] = flag(record)
    return record, body


def flag(r):
    names = ("speed", "omega", "gyro", "heading", "wheel")
    check(
        np.isfinite([float(r[k]) for k in names]).all()
        and all(float(r[k]) >= 0 for k in names)
        and int(r["clips"]) >= 0,
        "nonfinite or negative peak",
    )
    return int(
        int(r["clips"]) > 0
        or float(r["speed"]) >= 0.03
        or float(r["omega"]) >= 0.06
        or max(float(r["gyro"]), float(r["heading"])) > 1.3
        or float(r["wheel"]) >= 15
    )


def evaluate(job, proof=False):
    i, label, mu = job
    check(job in archive()[1], "unregistered job")
    prev = archive()[1][job]
    r = dict(
        case=i,
        label=label,
        mu=mu,
        **{k: prev[k] for k in ("n", "gap", "history", "phase", "rate")},
    )
    evidence = {}
    for src in FACTORS:
        tr = closed(job, src)
        r[f"mit_{src}"] = digest(tr["mit"])
        if proof:
            evidence[f"mit_{src}"] = tr["mit"]
        for f in FACTORS:
            a, body = playback(job, f, tr, src == f)
            tag = f"{src}{f}"
            r.update({tag + "_" + k: v for k, v in a.items()})
            if proof:
                evidence["body_" + tag] = body
    for k in SCORES:
        v = partition(*(r[tag + "_" + k] for tag in CELLS))
        r.update({k + "_" + m: x for m, x in v.items()})
    verify(r, job)
    return (r, evidence) if proof else r


def verify(r, job):
    i, label, mu = job
    check((int(r["case"]), r["label"], r["mu"]) == job, "job identity")
    old = archive()[1][job]
    check(
        all(str(r[k]) == str(old[k]) for k in ("n", "rate", "phase", "gap", "history")),
        "profile changed",
    )
    for src in FACTORS:
        fingerprint(r[f"mit_{src}"])
        base = archive()[src][job]
        tag = f"{src}{src}_"
        if src == 4:
            check(r["mit_4"] == base["mit"], "closed MIT identity")
        check(
            r[tag + "physical"] == base["physical_sha"]
            and int(r[tag + "issue"]) == 0
            and r[f"{src}1_applied"] == r[f"{src}4_applied"],
            "reference mismatch",
        )
        close(
            [float(r[tag + k]) for k in SCORES],
            [float(base[k]) for k in SCORES],
            "reference endpoints",
        )
    for tag in CELLS:
        a = {k[3:]: v for k, v in r.items() if k.startswith(tag + "_")}
        check(flag(a) == int(a["issue"]), "issue flag")
        close(float(a["goal"]), float(old["goal"]), "goal mismatch")
        for k in ("physical", "applied"):
            fingerprint(a[k])
    for k in SCORES:
        v = partition(*(float(r[tag + "_" + k]) for tag in CELLS))
        close(
            [float(r[k + "_" + m]) for m in v],
            list(v.values()),
            "changed decomposition",
        )


def read():
    start(STORE, plan(), True)
    check(
        {p.name for p in STORE.iterdir()}
        == {"selection.json", *(f for f, _ in blocks(jobs()))},
        "missing batch",
    )
    out = []
    for f, part in blocks(jobs()):
        a = rows(STORE / f)
        for r, job in zip(a, part, strict=True):
            verify(r, job)
        out.extend(a)
    return out


def collect(workers, resume):
    identity = plan()
    start(STORE, identity, resume)
    archive()
    with ProcessPoolExecutor(workers) as pool:
        for f, part in blocks(jobs()):
            path = STORE / f
            if not path.is_file():
                work = list(pool.map(evaluate, part))
                tmp = path.with_suffix(".part")
                tl.table(tmp, work)
                for r, k in zip(rows(tmp), part, strict=True):
                    verify(r, k)
                check(not path.exists(), "duplicate")
                tmp.rename(path)
                print(
                    f,
                    len(work),
                    sum(int(r[t + "_issue"]) for r in work for t in CELLS),
                    flush=True,
                )
            else:
                for r, k in zip(rows(path), part, strict=True):
                    verify(r, k)
    check(plan() == identity, "sources changed during experiment")


if __name__ == "__main__":
    ap = ArgumentParser(allow_abbrev=False)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--workers", type=int, choices=range(1, 31))
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.workers:
        collect(args.workers, args.resume)
    data = read()
    print(
        json.dumps(
            dict(
                conditions=len(data),
                replays=len(data) * 4,
                identity=len(data) * 2,
                issues={t: sum(int(r[t + "_issue"]) for r in data) for t in CELLS},
            )
        )
    )
