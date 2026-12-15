"""Independent offline MuJoCo synthetic arc trials."""

import csv, sys, json, math, hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import mujoco
from p30w_console.sim import D, library

HERE = Path(__file__).resolve().parent
SITE = "P44"
SCENE = library()[SITE][1][4][1]
CASES = [
    (v, k * w) for v in (0.25, 0.15, 0.35) for w in (0.5, 0.3, 0.7) for k in (1, -1)
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gap(x, y):
    W, H = SCENE["size"]
    return min(
        x,
        y,
        W - x,
        H - y,
        *(
            math.hypot(max(a - x, 0, x - b), max(c - y, 0, y - d))
            for a, c, b, d, z in SCENE["boxes"]
        ),
    )


def clearance(v, w):
    r = v / abs(w)
    return min(
        gap(
            SCENE["start"][0] + r * math.sin(i),
            SCENE["start"][1] + np.sign(w) * r * (1 - math.cos(i)),
        )
        for i in np.deg2rad(np.arange(176 if abs(w)==.7 else 126))
    )


def one(args):
    out, v, w = args
    rig = D.Environment(SITE, SCENE, [], "stable")
    assert rig.ms == 0 and len(rig.actions) == 160 and rig.monitor.stop
    assert rig.w.model.opt.timestep == 0.0005 and rig.w.period == 40
    name = f"v{round(v * 100):02d}_{'L' if w > 0 else 'R'}{round(abs(w) * 100):02d}"
    yaw0 = rig.states[-1][-1]
    min_gap = math.inf
    stop = None
    with (out / (name + ".csv")).open("x") as f:
        table = csv.writer(f)
        table.writerow(
            "cmd_ms state_ms phase req_vx req_vy req_wz cmd_vx cmd_vy cmd_wz x y z yaw vx vy vz wx wy wz center_gap_m still contact".split()
        )
        for n in range(950):
            if stop is None and (
                n == 700
                or np.sign(w)
                * math.degrees(math.remainder(rig.states[-1][-1] - yaw0, math.tau))
                >= (175 if abs(w)==.7 else 125)
            ):
                stop = n
            if stop is not None and n >= stop + 250:
                break
            req = (v, 0.0, w) if stop is None else (0.0, 0.0, 0.0)
            try:
                rig.step(req)
            except RuntimeError:
                if not rig.hit:
                    raise
            s = rig.states[-1]
            dist = gap(*s[:2])
            min_gap = min(min_gap, dist)
            table.writerow(
                [
                    rig.ms - 20,
                    rig.ms,
                    "turn" if stop is None else "brake",
                    *req,
                    *rig.cmd,
                    *s[:3],
                    s[-1],
                    *s[7:13],
                    dist,
                    int(rig.monitor.stop),
                    int(bool(rig.hit)),
                ]
            )
            if rig.hit:
                break
            assert not rig.fault and rig.cmd[1] == 0
    return dict(
        name=name,
        v=v,
        w=w,
        nominal_m=v / abs(w),
        modeled_clearance=clearance(v, w),
        actual_min_center_gap_m=min_gap,
        stop_cmd_ms=stop * 20 if stop else None,
        collision_ms=rig.ms if rig.hit else None,
        end_ms=rig.ms,
        stopped=bool(rig.monitor.stop),
        sha=sha(out / (name + ".csv")),
    )


def main():
    out = Path(sys.argv[1]).resolve()
    assert out.parent == HERE
    out.mkdir()
    assert (
        SCENE["start"] == [1.4, 5.4] and min(clearance(v, w) for v, w in CASES) > 0.65
    )
    dependencies = [
        "s2r_mapshift/world",
        "s2r_obstruction/world",
        "s2r_traction/hold_plant",
        "s2r_jointloop/mission",
        "patrol30/coupled",
    ]
    meta = dict(
        start=datetime.now(timezone.utc).isoformat(),
        mujoco=mujoco.__version__,
        site=SITE,
        scene=SCENE,
        inputs=CASES,
        script_sha=sha(__file__),
        files={k: sha(Path("Tools/p30w_motion") / (k + ".py")) for k in dependencies},
    )
    (out / "plan.json").write_text(json.dumps(meta, indent=2))
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        rows = []
        for row in pool.map(one, [(out, v, w) for v, w in CASES]):
            print(
                row["name"],
                row["stop_cmd_ms"],
                row["collision_ms"],
                row["stopped"],
                flush=True,
            )
            rows.append(row)
    (out / "trials.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
