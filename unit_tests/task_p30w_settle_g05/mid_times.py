"""Reproduce the 4,800 existing G05 analytic development endpoints. No policy interface."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from review import BASE, check, close, rows, load_trace
from mid_map import table
from delay_check import jobs, CONDITIONS, delayed
from preflight import contract, Observed, bind

DEST = BASE / "mid_times"
STEP = 0.02


def reconstruct(y, u):
    check(
        y.shape == (94,)
        and u.shape == (93,)
        and np.isfinite(y).all()
        and np.isfinite(u).all()
        and not u[18:].any(),
        "invalid measurement",
    )
    angle = np.degrees(np.unwrap(y) - y[0])
    goal = np.degrees(STEP * u[:18].sum())
    end = float(np.median(angle[68:93]))
    a, b, c = angle[18] - goal, angle[23] - angle[18], end - angle[23]
    close(a + b + c, end - goal, "sum")
    return dict(
        goal=goal,
        final=end,
        at_zero=a,
        first100=b,
        later=c,
        coast=b + c,
        error=end - goal,
        peak=float(abs(angle[18:93] - goal).max()),
    )


def joblist():
    hist = {
        (int(r["case"]), float(r["mu"]), r["bits"]): r
        for r in rows(BASE / "segments/measurements.csv")
        if r["bits"] in ("000", "111")
    }
    check(len(hist) == 1200, "missing end members")
    out = []
    old = jobs()
    for tag in CONDITIONS:
        key = {"nominal": "000", "all_4ms": "111"}.get(tag)
        lookup = table(tag)
        for (i, c, mu), b in old:
            out.append(
                (tag, i, c, mu, b, lookup[i, mu], hist[i, mu, key] if key else None)
            )
    return out


def extract(job):
    tag, i, c, mu, b, ref, _ = job
    check(
        ref["raw_sha"]
        == b["raw_sha"]
        == sha256(contract.source(c).tobytes()).hexdigest(),
        "identity",
    )
    seq = contract.rep.plan(c)[0]
    Observed.frames = len(seq) + 65
    Observed.taps = []
    with bind():
        contract.design.World = delayed(Observed, tag)
        score, tr = contract.run_ref(seq, c, mu, False)
        (w,) = Observed.taps
        check(
            w.tick == 40 * Observed.frames
            and int(b["steps"]) == score["steps"]
            and score["active"] == 18
            and score["width"] == 271
            and score["stop_ok"]
            and not (
                score["clips"] or score["limits"] or w.boundary or w.decision_limit
            ),
            "bad run",
        )
        digest = sha256(w.samples.tobytes()).hexdigest()
        check(
            digest == ref["physical_sha"]
            and score["error_deg"] == float(ref["angle_deg"]),
            "physical digest",
        )
        f = (Observed.frames - 93) * 40
        native = w.samples[f - 1 :: 10]
        check(
            native.shape == (373, 10)
            and np.array_equal(native[::4, 6:], tr["qpos"][-94:, 3:7])
            and np.array_equal(native[::4, :6], tr["qvel"][-94:, :6]),
            "start of tick",
        )
        last = w.samples[-1000:, :6]
        check(
            np.linalg.norm(last[:, :3], axis=1).max() < 0.03
            and np.linalg.norm(last[:, 3:], axis=1).max() < 0.06,
            "not stopped",
        )
        return dict(
            body=native.copy(),
            accepted=w.refs[-93:, 1].copy(),
            clocks=tr["clocks"][-94:].copy(),
            physical_sha=np.array(digest),
            raw_sha=np.array(ref["raw_sha"]),
        )


def yaw_radians(z):
    a, x, y, b = z["body"][:, 6:].T
    t = np.arctan2(2 * (a * b + x * y), 1 - 2 * (y * y + b * b))
    return np.unwrap(t) - t[0]


def assess(job, z):
    tag, i, c, mu, b, ref, earlier = job
    check(
        str(z["physical_sha"]) == ref["physical_sha"]
        and str(z["raw_sha"]) == b["raw_sha"] == ref["raw_sha"],
        "wrong profile",
    )
    check(
        z["body"].shape == (373, 10)
        and z["clocks"].shape == (94, 6)
        and all(np.isfinite(z[k]).all() for k in ("body", "clocks")),
        "broken frame stream",
    )
    close(np.linalg.norm(z["body"][:, 6:], axis=1), 1.0, "quaternion")
    close(z["accepted"], contract.shape(contract.source(c))[-93:], "accepted commands")
    v = reconstruct(yaw_radians(z)[::4], z["accepted"])
    close(v["goal"], float(b["area_deg"]), "command integral")
    close(v["error"], float(ref["angle_deg"]), "endpoint")
    if earlier is not None:
        close(v["at_zero"] + v["goal"], float(earlier["angle_at_zero_deg"]), "zero")
        close(v["coast"], float(earlier["coast_deg"]), "tail")
        close(v["error"], float(earlier["error_deg"]), "historical")
    return dict(
        case=i,
        mu=mu,
        label=tag,
        rate=c["rate"],
        phase=c["phase_index"],
        n=c["n"],
        history=c["history"],
        gap=c["gap"],
        main_clock=z["clocks"][0, 0],
        offset=z["clocks"][0, 1],
        slow_clock=z["clocks"][0, 2],
        body_wz0=z["body"][0, 5],
        body_wz_zero=z["body"][72, 5],
        **v,
        physical_sha=ref["physical_sha"],
    )


def path(job, dest=DEST):
    tag, i, _, mu, *_ = job
    return dest / f"{tag}_{i:03d}_{mu}.npz"


def run(job):
    f = path(job)
    if not f.exists():
        z = extract(job)
        assess(job, z)
        tmp = f.with_suffix(".part")
        with tmp.open("xb") as out:
            np.savez_compressed(out, **z)
        check(not f.exists(), "collision")
        tmp.rename(f)
    return assess(job, load_trace(f))["error"]


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--workers", type=int, choices=range(1, 31), required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    data = joblist()
    check(len(data) == 4800, "coverage")
    DEST.mkdir(exist_ok=args.resume)
    stamp = DEST / "identity.txt"
    token = sha256((repr(data) + Path(__file__).read_text()).encode()).hexdigest()
    if args.resume:
        check(stamp.read_text() == token, "different inputs")
    else:
        with stamp.open("x") as f:
            f.write(token)
    with ProcessPoolExecutor(args.workers) as pool:
        for j, m in enumerate(pool.map(run, data), 1):
            if j % 100 == 0:
                print(j, "of", len(data), flush=True)


if __name__ == "__main__":
    main()
