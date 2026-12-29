"""Synthetic pause stress. No hardware interface, RL policy or archived D input."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import shutil
import sys
import numpy as np
from core_v01.__main__ import simulate, ZERO
from core_v03.continuous import Controller
from core_v03.controller import Controller as Previous
from dev import write
from validation import HERE, V3, utc, inputs, digest, need, save

RATES = (1.30, -1.30, 0.36, -0.36, 0.18, -0.18)
FILES = [
    V3 / "continuous/__init__.py",
    V3 / "continuous/__main__.py",
    V3 / "continuous/sim",
    HERE / "pauses.py",
    HERE / "连续时钟复核.md",
]
PARAM = list(product(("step", "cosine"), RATES, (-1, 1), range(25, 49)))


def source():
    return {p.name: digest(p) for p in FILES}


def motion(w, shape):
    amp = np.ones(150)
    if shape == "cosine":
        bridge = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, 26) / 25.0)
        amp[:25] = bridge
        amp[-25:] = bridge[::-1]
    return [("spin", "walk", (0.0, 0.0, w * j)) for j in amp]


def test(job):
    folder, stage, i, params = job
    shape, w, sign, pause = params
    r = dict(id=i, shape=shape, w=w, switch=sign == -1, pause=pause)
    steps = (
        [("start", "stand", ZERO)] * 65
        + motion(w, shape)
        + [("wait", "walk", ZERO)] * pause
        + motion(w * sign, shape)
        + [("end", "stand", ZERO)] * 75
    )
    split = 215 + pause
    try:
        ctl = (Controller if stage == "new" else Previous)()
        v = simulate(steps, {}, controller=ctl)
        difference = np.diff(v["saturation"], axis=0, prepend=0)
        end = v["post_final_qvel"]
        jumps = np.diff(v["mit"][split - 1 : split + 150], axis=0)
        r.update(
            clips=int(difference.sum()),
            calf_adjustments=getattr(
                ctl, "calf_adjustments", np.zeros(4, dtype=int)
            ).tolist(),
            max_calf_change=getattr(ctl, "max_calf_change", 0.0),
            leg_neutral=bool(np.all(v["mit"][split - 1, :12] == v["mit"][64, :12])),
            speed=float(np.linalg.norm(end[:3])),
            rate=float(np.linalg.norm(end[3:6])),
            peak_tilt=float(
                np.degrees(np.arccos(np.clip(-v["observation"][:, 5], -1, 1))).max()
            ),
            xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
            jump_leg=float(abs(jumps[:, :12, 0]).max()),
            jump_wheel=float(abs(jumps[:, 12:, 1]).max()),
            zero_speed_before_next=bool(not np.any(v["accepted"][split - 1])),
            neutral_before_next=bool(np.all(v["mit"][split - 1] == v["mit"][64])),
            first_issue=[
                (int(k - split), int(j), int(difference[k, j]))
                for k, j in np.argwhere(difference)[:5]
            ],
            transition_yaw_deg=float(
                np.degrees((v["yaw"][-1] - v["yaw"][split]) * np.sign(w * sign))
            ),
        )
        r["ok"] = r["clips"] == 0 and r["speed"] < 0.03 and r["rate"] < 0.06
        if not r["ok"]:
            r["trace"] = save(folder / f"case-{i}.npz", v)
    except Exception as exc:
        r.update(ok=False, error=str(exc))
    return r


def summary(rows):
    for shape in ("step", "cosine"):
        t = [r for r in rows if r["shape"] == shape]
        print(
            shape,
            len(t),
            "not neutral",
            sum(not r.get("neutral_before_next") for r in t),
        )
        for v in RATES:
            sel = [r for r in t if r["w"] == v]
            failed = [r["id"] for r in sel if not r["ok"]]
            print(
                v,
                "issues",
                len(failed),
                failed[:4],
                "worst tilt",
                round(max(r.get("peak_tilt", 0) for r in sel), 3),
            )


def run(folder, stage):
    folder.mkdir(exist_ok=False)
    start = dict(utc=utc(), inputs=inputs(), source=source(), stage=stage, samples=0)
    for p in FILES:
        shutil.copyfile(p, folder / p.name)
    write(folder / "run.json", start)
    jobs = [(folder, stage, i, param) for i, param in enumerate(PARAM)]
    rows = []
    with ProcessPoolExecutor(12) as pool:
        for r in pool.map(test, jobs):
            rows.append(r)
            if len(rows) % 96 == 0:
                print(utc(), len(rows), sum(not row["ok"] for row in rows), flush=True)
    write(folder / "pauses.json", rows)
    need(
        start["source"] == source() and start["inputs"] == inputs(),
        "pause version changed",
    )
    write(
        folder / "summary.json",
        dict(
            utc=utc(),
            n=len(rows),
            sha256=digest(folder / "pauses.json"),
            issues=[r["id"] for r in rows if not r["ok"]],
        ),
    )
    summary(rows)


if __name__ == "__main__":
    name, kind = sys.argv[1:]
    need(kind in ("previous", "new") and Path(name).name == name, "run")
    run(HERE / "development" / name, kind)
