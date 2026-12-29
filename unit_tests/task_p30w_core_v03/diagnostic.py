"""Check archived low-rate, aborted C recordings separately; never used to fit the gait."""

from pathlib import Path
import numpy as np
from signals import NAMES, digest, need, dominant, real


def slow():
    from s2r_recovery import time_replay as tm

    folder = (
        real.EXPERIMENT
        / "P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入"
    )
    mapping = [tm.e.AXES.index(n) for n in NAMES]
    out = {}
    for key, stem in tm.C.items():
        path = folder / (stem + ".npz")
        d = tm.load(
            path, False
        )  # checks device, source digest, schema, clocks, aborted
        t = d["cmd_board_ns"]
        nonzero = np.flatnonzero(d["cmd"][:, 2] != 0.0)
        need(len(nonzero) > 1 and (np.diff(nonzero) == 1).all(), "interrupted request")
        m = d["cmd"][nonzero]
        need((m == m[0]).all() and not m[0, :2].any(), "mixed request")
        a, b = int(t[nonzero[0]]), int(t[nonzero[-1]])
        info = dict(
            session="C",
            status="aborted",
            training=False,
            name=stem,
            native_sha256=digest(path),
            arbitration_sha256=digest(Path(d["path"])),
            command=float(m[0, 2]),
            duration_s=float((b - a) * 1e-9),
        )
        for label, field in (
            ("target", "target"),
            ("state", "feedback"),
            ("imu", "gyro"),
            ("cmd", "arbitration"),
        ):
            grid = d[label + "_board_ns"]
            k = (grid >= a + 10**9) & (grid < b - 10**9)
            y = d[label][k]
            need(len(y) > 31, "short")
            st = grid[k]
            info[field + "_n"] = len(y)
            info[field + "_max_gap_ms"] = float(np.diff(st).max() * 1e-6)
            if field == "gyro":
                info["gyro_mean"] = float(y[:, 5].mean())
                info["gyro_std"] = float(y[:, 5].std())
            if field in ("target", "feedback"):
                q = y[:, mapping[:12], 0]
                info[field + "_hz"] = dominant((st - st[0]) * 1e-9, q)
                info[field + "_q_std"] = float(q.std(0).mean())
                info[field + "_wheel_mean"] = y[:, mapping[12:], 1].mean(0).tolist()
                if field == "feedback":
                    need((y[:, :, 6] == 0).all(), "state")
        out[key] = info
    return out
