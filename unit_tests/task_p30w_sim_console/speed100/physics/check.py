from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys, json, csv, math, hashlib, inspect
import numpy as np
import mujoco
from p30w_console.sim import D, library
from s2r_traction import hold_plant

HERE = Path(__file__).resolve().parent
SCENE = library()["P44"][1][4][1]
CASES = [
    ("straight100", 1.0, 0.0),
    ("left", 1.0, 0.5),
    ("right", 1.0, -0.5),
    ("straight70", 0.70, 0.0),
    ("straight35", 0.35, 0.0),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(path, rows):
    with path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class Clips:
    def __init__(self):
        self.events = []

    def __getattr__(self, n):
        return getattr(np, n)

    def clip(self, x, a, b, *args, **kwargs):
        y = np.clip(x, a, b, *args, **kwargs)
        self.events.append((x.shape[-1], int(np.count_nonzero(y != x))))
        return y


def one(args):
    out, name, v, w = args
    rig = D.Environment("P44", SCENE, [], "stable")
    s0 = rig.states[-1]
    actor = rig.w.actor.driver.walk
    assert rig.ms == 0 and rig.monitor.stop and rig.w.period == 40
    assert actor._fields[0] or len(actor._fields)
    widths = dict(
        base_ang_vel_nad=3,
        projected_gravity_nad=3,
        joint_pos_rel_nad=12,
        joint_vel_rel_nad=16,
        actions_gt=16,
        base_commands_gt=3,
    )
    offset = sum(
        widths[k] for k in actor._fields[: actor._fields.index("base_commands_gt")]
    )
    scale = np.array(actor._scales["base_commands_gt"])
    inputs = []
    prev = actor.step

    def record(omega, gravity, q, dq, command):
        result = prev(omega, gravity, q, dq, command)
        obs = actor._history[-1, offset : offset + 3]
        np.testing.assert_array_equal(obs, (command * scale).astype(np.float32))
        inputs.append(np.array(command))
        return result

    actor.step = record
    ct, co = Clips(), Clips()
    rows = []
    with (
        patch.object(hold_plant, "np", ct),
        patch.object(inspect.getmodule(type(actor)), "np", co),
    ):
        for n in range(350):
            ct.events.clear()
            co.events.clear()
            inputs.clear()
            req = (v, 0, w) if n < 150 else (0.0, 0.0, 0.0)
            try:
                rig.step(req)
            except RuntimeError:
                if not rig.hit:
                    raise
            s = rig.states[-1]
            assert len(inputs) == int(any(abs(rig.cmd) > 1.0e-10))
            if inputs:
                np.testing.assert_array_equal(inputs[0], rig.cmd)
            assert rig.hit or len(ct.events) == 40
            assert all(k == 16 for k, c in ct.events)
            mat = np.empty(9)
            mujoco.mju_quat2Mat(mat, s[3:7])
            body = mat.reshape((3, 3)).T @ s[7:10]
            rows.append(
                dict(
                    cmd_ms=rig.ms - 20,
                    state_ms=rig.ms,
                    req_vx=req[0],
                    req_wz=req[2],
                    cmd_vx=rig.cmd[0],
                    cmd_vy=rig.cmd[1],
                    cmd_wz=rig.cmd[2],
                    walk=int(bool(inputs)),
                    x=s[0],
                    y=s[1],
                    yaw=s[-1],
                    body_vx=body[0],
                    body_vy=body[1],
                    gyro_z=s[12],
                    stopped=int(rig.monitor.stop),
                    contact=int(bool(rig.hit)),
                    saturated_torque=sum(c for k, c in ct.events),
                    saturated_obs=sum(c for k, c in co.events if k > 16),
                    saturated_action=sum(c for k, c in co.events if k <= 16),
                )
            )
            if rig.hit:
                break
    dump(out / (name + ".csv"), rows)
    assert not any(r["contact"] for r in rows) and len(rows) == 350
    A = rows[100:150]
    vx = np.array([r["body_vx"] for r in A])
    wz = np.array([r["gyro_z"] for r in A])
    end = rows[149]
    dv = abs(vx[:25].mean() - vx[25:].mean())
    dw = abs(wz[:25].mean() - wz[25:].mean())
    assert all(
        (r["cmd_vx"], r["cmd_vy"], r["cmd_wz"]) == (v, 0, w) and r["walk"] for r in A
    )
    arrival = next(r["cmd_ms"] for r in rows if r["cmd_vx"] == v)
    return dict(
        name=name,
        initial_sha=hashlib.sha256(s0.tobytes()).hexdigest(),
        request_v=v,
        request_w=w,
        cmd_ms=arrival,
        actor_v=end["cmd_vx"],
        actor_w=end["cmd_wz"],
        body_vx=vx.mean(),
        std_vx=vx.std(),
        body_wz=wz.mean(),
        std_wz=wz.std(),
        delta_v=dv,
        delta_w=dw,
        steady=dv <= 0.05 and dw <= 0.1,
        dx=end["x"] - s0[0],
        dy=end["y"] - s0[1],
        distance=math.dist([end["x"], end["y"]], s0[:2]),
        yaw_deg=math.degrees(end["yaw"] - s0[-1]),
        final_stop=rows[-1]["stopped"],
        contacts=sum(r["contact"] for r in rows),
        **{
            key: sum(r[key] for r in rows[:150])
            for key in ("saturated_torque", "saturated_obs", "saturated_action")
        },
        brake_clips=sum(r["saturated_torque"] for r in rows[150:]),
    )


if __name__ == "__main__":
    q = Path(sys.argv[1]).resolve()
    assert q.parent == HERE and __debug__
    q.mkdir()
    sources = [
        "Tools/p30w_motion/" + k + ".py"
        for k in ["s2r_traction/hold_plant", "s2r_obstruction/world", "patrol30/body"]
    ] + ["unit_tests/task_p30w_sim_real/interactive/policy_input.py"]
    (q / "config.json").write_text(
        json.dumps(
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                mujoco=mujoco.__version__,
                script=sha(__file__),
                scenes=SCENE,
                source={s: sha(s) for s in sources},
            ),
            indent=2,
        )
    )
    with ProcessPoolExecutor(5) as pool:
        data = list(pool.map(one, [(q, *k) for k in CASES]))
    assert len(set(r["initial_sha"] for r in data)) == 1
    dump(q / "summary.csv", data)
    for row in data:
        print(row)
