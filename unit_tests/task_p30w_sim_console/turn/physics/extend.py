"""Isolated control-vector simulation, no server or hardware."""

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import math
import mujoco
import numpy as np
from p30w_console.sim import D, library

assert __debug__
here = Path(__file__).resolve().parent
site = "P75"
scene = library()[site][1][4][1]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def relative(a, b):
    x, y = b[:2] - a[:2]
    t = a[-1]
    return (
        math.cos(t) * x + math.sin(t) * y,
        -math.sin(t) * x + math.cos(t) * y,
        math.degrees(math.remainder(b[-1] - t, 2 * math.pi)),
    )


def run(speed, turn, stream):
    scope = D.Environment(site, scene, [], "stable")
    assert scope.ms == 0 and len(scope.actions) == 160 and scope.monitor.stop
    assert scope.w.period == 40 and scope.w.model.opt.timestep == 0.0005
    phases = [
        ("approach", 35, speed, 0.0),
        ("curve", 160, speed, 2 * speed * turn),
        ("release", 40, speed, 0.0),
        ("stop", 90, 0.0, 0.0),
    ]
    pos = [scope.states[-1]]
    n_joint = 0
    for phase, n, v, w in phases:
        for i in range(n):
            scope.step((v, 0, w))
            a = scope.actions[-1]
            s = scope.states[-1]
            assert not scope.hit and not scope.fault and a[0] + 20 == scope.ms
            assert a[3] == a[6] == 0.0
            if phase == "curve" and turn and a[2] > 0 and a[4] * turn > 0:
                n_joint += 1
            if phase == "release":
                assert a[2] == speed
            stream.writerow(
                (
                    speed,
                    turn,
                    phase,
                    a[0],
                    scope.ms,
                    *a[5:],
                    *a[2:5],
                    *s[:3],
                    s[-1],
                    *s[7:13],
                    int(scope.monitor.stop),
                    int(bool(scope.hit)),
                )
            )
        np.testing.assert_array_equal(a[2:5], [v, 0.0, w])
        pos.append(s)
    dx, dy, yaw = relative(pos[1], pos[2])
    post_x, post_y, post_yaw = relative(pos[2], pos[3])
    print(
        speed,
        turn,
        round(dx, 4),
        round(dy, 4),
        round(yaw, 2),
        round(post_x, 4),
        bool(scope.monitor.stop),
        flush=True,
    )
    return dict(
        v=speed,
        turn=turn,
        w=2 * speed * turn,
        dx=dx,
        dy=dy,
        yaw=yaw,
        post_x=post_x,
        post_y=post_y,
        post_yaw=post_yaw,
        both=n_joint,
        stop=bool(scope.monitor.stop),
        last_speed=math.hypot(*s[7:9]),
        last_gyro=s[12],
        contacts=0,
    )


def main():
    path = Path(sys.argv[1]).resolve()
    assert path.parent == here
    path.mkdir()
    sources = [
        "s2r_mapshift/world",
        "s2r_obstruction/world",
        "s2r_traction/hold_plant",
        "s2r_jointloop/mission",
        "patrol30/coupled",
    ]
    meta = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        site=site,
        scene=scene,
        python=sys.version,
        mujoco=mujoco.__version__,
        source={k: digest(Path("Tools/p30w_motion") / (k + ".py")) for k in sources},
        script=digest(__file__),
    )
    (path / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    with (path / "steps.csv").open("x") as f:
        table = csv.writer(f)
        table.writerow(
            "v turn phase cmd_ms state_ms req_vx req_vy req_wz cmd_vx cmd_vy cmd_wz x y z yaw_rad vx vy vz wx wy wz still contact".split()
        )
        data = [run(v, k, table) for v in (0.15,) for k in (0, 1, -1)]
    with (path / "results.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
    for r in data:
        assert r["dx"] > 0.05 and r["post_x"] > 0 and r["stop"], r
        k = r["turn"]
        if k:
            ref = next(s for s in data if s["v"] == r["v"] and not s["turn"])
            assert r["both"] == 160 and k * r["dy"] > 0 and k * r["yaw"] > 0, r
            assert (
                k * (r["dy"] - ref["dy"]) > 0.01 and k * (r["yaw"] - ref["yaw"]) > 5
            ), r
    print(f"{len(data)}/{len(data)} PASS")


if __name__ == "__main__":
    main()
