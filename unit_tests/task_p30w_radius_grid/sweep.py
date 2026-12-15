"""Standalone planar sweep, using the local console's manual dynamics only."""

import csv
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import mujoco
from p30w_console.control import vector
from p30w_console.sim import MODEL, D, library

SCENE = dict(
    library()["P44"][1][4][1], size=[200, 200], start=[100, 100], boxes=[], points=[]
)
CASES = [
    (v / 10, s * w / 10) for w in range(1, 8) for v in range(1, 11) for s in (1, -1)
]
ROOT = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def one(out, v, w):
    left = w > 0
    name = f"v{round(v * 100):02d}_{'L' if left else 'R'}{round(abs(w) * 100):02d}"
    req = vector("wq" if left else "we", v, abs(w))
    assert req == (v, 0, w)
    rig = D.Environment("P44", SCENE, [], "stable")
    assert rig.ms == 0 and rig.monitor.stop and len(rig.actions) == 160
    assert rig.w.period == 40 and rig.w.model.opt.timestep == 0.0005
    dest = out / "raw" / (name + ".csv")
    start = list(rig.states[-1][:3])
    delta = 0.0
    gap = math.inf
    stop = None
    with dest.with_suffix(".part").open("x") as f:
        table = csv.writer(f)
        table.writerow(
            "cmd_ms state_ms phase req_vx req_vy req_wz cmd_vx cmd_vy cmd_wz x y z yaw vx vy vz wx wy wz center_gap_m still contact".split()
        )
        while True:
            if stop is None and (
                rig.ms >= 60000
                or (rig.ms >= 6000 and math.degrees(delta) * (1 if left else -1) >= 150)
            ):
                stop = rig.ms
            if stop is not None and rig.ms >= stop + 5000:
                break
            request = req if stop is None else (0.0, 0.0, 0.0)
            last = rig.states[-1][-1]
            try:
                rig.step(request)
            except RuntimeError:
                if not rig.hit:
                    raise
            a = rig.states[-1]
            if rig.ms > 2000 and stop is None:
                delta += math.remainder(a[-1] - last, math.tau)
            dist = min(a[0], a[1], 200 - a[0], 200 - a[1])
            gap = min(gap, dist)
            table.writerow(
                [
                    rig.ms - 20,
                    rig.ms,
                    "turn" if stop is None else "brake",
                    *request,
                    *rig.cmd,
                    *a[:3],
                    a[-1],
                    *a[7:13],
                    dist,
                    int(rig.monitor.stop),
                    int(bool(rig.hit)),
                ]
            )
            if rig.hit:
                break
            assert not rig.fault and rig.cmd[1] == 0
    dest.with_suffix(".part").rename(dest)
    row = dict(
        name=name,
        v=v,
        w=w,
        nominal_m=v / abs(w),
        actual_min_center_gap_m=gap,
        stop_cmd_ms=stop,
        collision_ms=rig.ms if rig.hit else None,
        end_ms=rig.ms,
        stopped=bool(rig.monitor.stop),
        sha=sha(dest),
        warm_start=start,
        turn_deg=math.degrees(delta),
    )
    dest.with_suffix(".json").write_text(json.dumps(row))
    return row


def main():
    out = Path(sys.argv[1]).resolve()
    assert out.parent == ROOT
    out.mkdir()
    (out / "raw").mkdir()
    probe = D.Environment("P44", SCENE, [], "stable")
    session = probe.w.actor.driver.walk._session
    path = getattr(session, "_model_path", None)
    loaded = {
        Path(x.__file__).resolve()
        for x in sys.modules.values()
        if getattr(x, "__file__", None)
    }
    deps = sorted(
        p for p in Path("Tools/p30w_motion").rglob("*.py") if p.resolve() in loaded
    )
    meta = dict(
        time=datetime.now(timezone.utc).isoformat(),
        mujoco=mujoco.__version__,
        scene=SCENE,
        inputs=CASES,
        script_sha=sha(__file__),
        urdf=sha(MODEL / "p30w_c0_hw0d3.urdf"),
        policy_path=str(path),
        policy_sha=sha(path) if path else None,
        files={str(p): sha(p) for p in deps},
    )
    (out / "plan.json").write_text(json.dumps(meta, indent=2))
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        jobs = [pool.submit(one, out, *pair) for pair in CASES]
        rows = []
        for job in as_completed(jobs):
            r = job.result()
            rows.append(r)
            print(
                len(rows),
                r["name"],
                r["stop_cmd_ms"],
                round(r["turn_deg"], 2),
                r["collision_ms"],
                r["stopped"],
                flush=True,
            )
    (out / "trials.json").write_text(
        json.dumps(sorted(rows, key=lambda r: (r["v"], abs(r["w"]), -r["w"])), indent=2)
    )


if __name__ == "__main__":
    main()
