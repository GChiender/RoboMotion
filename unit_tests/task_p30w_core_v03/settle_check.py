"""Offline reproduction of V0.3.5 and slow-speed release tests. Does not run PPO."""

from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
from itertools import product
import numpy as np

from core_v03 import settling, braking
from core_v03.controller import Q_STAND
from core_v01.__main__ import experiment, simulate
from validation import HERE, need, read, write, utc, digest, table, save
import recheck
import slow_check

LOW = HERE / "development/slow03"
ROOT = HERE / "development/brake03"
CODE = Path(settling.__file__).parent
STOPS = HERE / "development/slow_stops"
MODEL = {"base": braking.Controller, "warm": None, "both": settling.Controller}


def config():
    m = recheck.private("final_check")
    m.phase_feedback = settling
    m.LOW = LOW
    m.ROOT = ROOT
    m.CODE = CODE
    m.COMMON = [
        CODE / "__init__.py",
        CODE / "__main__.py",
        CODE / "sim",
        Path(__file__).resolve(),
        HERE / "test_settling.py",
        HERE / "慢转停车复核.md",
        HERE / "final_check.py",
        HERE / "单时钟验证.md",
    ]
    return m


class RecordOnly(settling.Controller):
    def step(self, omega, gravity, q, dq, command, mode="walk"):
        return braking.Controller.step(self, omega, gravity, q, dq, command, mode)


MODEL["warm"] = RecordOnly


def check_stop(job):
    stage, w, n = job
    ctl = MODEL[stage]()
    o = dict(model=stage, w=w, n=n)
    try:
        v = simulate(*experiment("custom", (0.0, 0.0, w), n * 0.02), controller=ctl)
        need(int((v["label"] == "custom").sum()) == n, "wrong duration")
        clips = np.diff(v["saturation"], axis=0, prepend=0)
        speed, rate = [
            float(np.linalg.norm(y)) for y in np.split(v["post_final_qvel"][:6], 2)
        ]
        o.update(
            clips=int(clips.sum()),
            speed=speed,
            rate=rate,
            hits=[
                (int(a - 65 - n), int(b), int(clips[a, b]))
                for a, b in np.argwhere(clips)[:8]
            ],
            xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
            yaw=float(np.degrees(v["yaw"][-1] - v["yaw"][65])),
            stop_yaw=float(np.degrees(v["yaw"][-1] - v["yaw"][65 + n])),
            final_error=float(np.max(np.abs(v["q"][-1, :12] - Q_STAND[:12]))),
            touched=getattr(ctl, "hip_touched", np.zeros(4, dtype=int)).tolist(),
            changed=getattr(ctl, "max_adjustment", 0.0),
        )
        o["ok"] = bool(not o["clips"] and speed < 0.03 and rate < 0.06)
        if not o["ok"] or o["changed"]:
            o["trace"] = save(STOPS / f"{stage}_{w}_{n}.npz", v)
    except Exception as e:
        o.update(ok=False, error=str(e))
    return o


def release():
    m = config()
    m.high().check(ROOT)
    STOPS.mkdir(exist_ok=False)
    write(
        STOPS / "start.json",
        dict(start=utc(), code=m.high().hashes(), training_samples=0),
    )
    jobs = list(product(MODEL, (0.18, -0.18), range(150, 316)))
    with ProcessPoolExecutor(10) as pool:
        rows = []
        for item in pool.map(check_stop, jobs):
            rows.append(item)
            if len(rows) % 166 == 0:
                group = rows[-166:]
                print(
                    item["model"],
                    item["w"],
                    "issues",
                    sum(not r["ok"] for r in group),
                    "adjusted",
                    sum(r.get("changed", 0) > 0 for r in group),
                    flush=True,
                )
    m.high().check(ROOT)
    write(STOPS / "rows.json", rows)
    cols = [k for k in rows[0] if k != "trace"] + ["error"]
    table(STOPS / "慢转停车.csv", [{k: r.get(k) for k in cols} for r in rows])
    write(
        STOPS / "index.json",
        dict(
            end=utc(), n=len(rows), files={p.name: digest(p) for p in STOPS.iterdir()}
        ),
    )


def negative():
    m = config()
    need(m.low().identity() == read(LOW / "run.json")["source"], "changed version")
    q = recheck.private("slow_check")
    q.Clock = q.Controller = settling.Controller
    dest = LOW / "aborted"
    dest.mkdir(exist_ok=False)
    items = []
    for k in slow_check.tm.C:
        _, rows, trace = q.check(k)
        need(rows[-1]["model"] == "v032", "wrong label")
        items.append({**rows[-1], "model": "v035"})
        save(
            dest / (k + ".npz"),
            {
                key.replace("v032", "v035"): val
                for key, val in trace.items()
                if not key.startswith(("v02", "v031"))
            },
        )
    write(dest / "scores.json", items)
    write(
        dest / "index.json",
        dict(
            utc=utc(),
            count=len(items),
            accepted_trials=0,
            training_samples=0,
            files={p.name: digest(p) for p in dest.iterdir()},
        ),
    )


if __name__ == "__main__":
    for action in sys.argv[1:]:
        if action == "release":
            release()
        elif action == "C":
            negative()
        else:
            config().run(action)
