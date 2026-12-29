"""Versioned simulations used only after G04. No neural model or action interface."""

from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace
import shutil
import numpy as np
from core_v03 import braking
from core_v03.continuous import Controller as Previous
from core_v01.__main__ import simulate, ZERO
from core_v01 import real
from signals import HERE, PAIRS, need, digest, recording
from validation import utc, read, write, save
import recheck
import brake
import pauses

CODE = Path(braking.__file__).parent


def files():
    return [
        CODE / "__init__.py",
        CODE / "__main__.py",
        CODE / "sim",
        Path(__file__).resolve(),
        HERE / "test_decelerate.py",
        HERE / "制动候选核验.md",
        HERE / "braking/index.json",
    ]


def hashes():
    return {f.name: digest(f) for f in files()}


def pair(job):
    folder, key = job
    d = recording(key)
    ctl = braking.Controller()
    seq = [(PAIRS[key], "walk", u) for u in d["u"]]
    v = simulate(seq, real.observed_initial(d), controller=ctl)
    return brake.assess("candidate", key, d, v, ctl.modified)


def spin(job):
    folder, stage, shape, w, n = job
    ctl = braking.Controller() if stage == "next" else Previous()
    ref = pauses.motion(w, shape)
    steps = (
        [("start", "stand", ZERO)] * 65
        + ref[:75]
        + [ref[75]] * (n - 150)
        + ref[75:]
        + [("stop", "stand", ZERO)] * 75
    )
    info = dict(variant=stage, shape=shape, w=w, n=n)
    try:
        v = simulate(steps, {}, controller=ctl)
        ctrl = v["mit"][:, 12:, 1]
        i = 65 + n
        clip = np.diff(v["saturation"], axis=0, prepend=0)
        speed = float(np.linalg.norm(v["post_final_qvel"][:3]))
        rate = float(np.linalg.norm(v["post_final_qvel"][3:6]))
        info.update(
            clips=int(clip.sum()),
            triggers=[
                (int(a - i), int(b), int(clip[a, b])) for a, b in np.argwhere(clip)[:5]
            ],
            speed=speed,
            rate=rate,
            xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
            peak_tilt=float(
                np.degrees(np.arccos(np.clip(-v["observation"][:, 5], -1, 1))).max()
            ),
            final_yaw_deg=float(np.degrees(v["yaw"][-1] - v["yaw"][65]) * np.sign(w)),
            brake_yaw_deg=float(np.degrees(v["yaw"][-1] - v["yaw"][i]) * np.sign(w)),
            speed_hits=int((abs(ctrl) >= 15).sum()),
            calf_adjustments=ctl.calf_adjustments.tolist(),
        )
        info["ok"] = info["clips"] == 0 and speed < 0.03 and rate < 0.06
        if not info["ok"]:
            info["trace"] = save(folder / f"{stage}-{shape}-{w}-{n}.npz", v)
    except Exception as exc:
        info.update(ok=False, error=str(exc))
    return info


def mark(root):
    recheck.passed()
    brake.verify()
    root.mkdir(exist_ok=False)
    for f in files():
        shutil.copyfile(f, root / f.name)
    write(
        root / "run.json",
        dict(
            start=utc(),
            source=hashes(),
            samples=0,
            after_group="G04",
            hardware_output=False,
        ),
    )


def check(root):
    rec = read(root / "run.json")
    need(rec["source"] == hashes(), "source changed")
    for f in files():
        need(digest(root / f.name) == digest(f), f.name)


def batch(root, mode):
    check(root)
    folder = root / mode
    if mode == "pairs":
        with ProcessPoolExecutor(2) as pool:
            brake.save_batch(folder, pool.map(pair, [(folder, k) for k in PAIRS]))
        return
    folder.mkdir(exist_ok=False)
    if mode == "pauses":
        module = recheck.private("pauses")
        module.Controller = braking.Controller
        fn = module.test
        jobs = [(folder, "new", i, job) for i, job in enumerate(pauses.PARAM)]
    elif mode == "spins":
        speeds = (0.45, 0.72, 0.90, 1.1, 1.2, 1.3)
        ws = [v * sign for v in speeds for sign in (1, -1)]
        fn = spin
        jobs = list(
            product(
                [folder], ["previous", "next"], ["step", "cosine"], ws, range(150, 174)
            )
        )
    elif mode == "speeds":
        module = recheck.private("stress")
        module.Controller = braking.Controller
        fn = module.measure
        jobs = [(folder, "full", i, *case) for i, case in enumerate(module.cases(True))]
    elif mode == "changes":
        module = recheck.private("transition")
        module.Controller = braking.Controller
        fn = module.change
        jobs = list(
            product(
                [folder],
                ["full"],
                ("arc", "cross", "reverse", "slow"),
                (0.18, -0.18, 0.36, -0.36, 1.3, -1.3),
            )
        )
    else:
        raise ValueError(mode)
    with ProcessPoolExecutor(10) as pool:
        rows = []
        for item in pool.map(fn, jobs):
            rows.append(item)
            if len(rows) % 192 == 0:
                print(
                    mode,
                    len(rows),
                    sum(not r.get("ok", True) for r in rows),
                    flush=True,
                )
    check(root)
    write(folder / "rows.json", rows)
    issues = [
        i
        for i, r in enumerate(rows)
        if "fail" in r
        or "error" in r
        or r["clips"]
        or not r.get("ok", True)
        or r.get("speed", 0) >= 0.03
        or r.get("rate", 0) >= 0.06
        or r.get("stop", [0, 0])[0] >= 0.03
        or r.get("stop", [0, 0])[1] >= 0.06
    ]
    write(
        folder / "summary.json",
        dict(
            end=utc(),
            n=len(rows),
            issues=issues,
            files={p.name: digest(p) for p in folder.iterdir()},
        ),
    )
    print(mode, len(rows), "issues", len(issues), issues[:15], flush=True)


def runner(root):
    m = recheck.private("validation")
    m.controller = SimpleNamespace(Controller=braking.Controller, Base=recheck.Base)
    m.DEST = root
    m.locked = lambda: check(root)
    return m


def main():
    name, *modes = sys.argv[1:]
    need(name.isalnum() and name.startswith("brake"), "name")
    root = HERE / "development" / name
    for mode in modes:
        if mode == "seal":
            mark(root)
        elif mode == "rooms":
            runner(root).rooms_check()
        elif mode == "flat":
            runner(root).compatibility()
        else:
            batch(root, mode)


if __name__ == "__main__":
    main()
