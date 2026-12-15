"""Recompute dynamics without taps. Verify the supplied traces and measurements."""

import csv
import hashlib
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from p30w_console.sim import D, library

assert __debug__
root = Path(__file__).resolve().parent / "first"


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def trial(summary):
    rows = read(summary["name"])
    rig = D.Environment("P44", library()["P44"][1][4][1], [], "stable")
    assert (
        hashlib.sha256(rig.states[-1].tobytes()).hexdigest() == summary["initial_sha"]
    )
    assert len(rows) == 350
    total = 0
    for i, r in enumerate(rows):
        a, b = [float(r[k]) for k in ["req_vx", "req_wz"]]
        assert (a, b) == (
            (float(summary["request_v"]), float(summary["request_w"]))
            if i < 150
            else (0, 0)
        )
        rig.step((a, 0.0, b))
        assert rig.ms == int(r["state_ms"]) == int(r["cmd_ms"]) + 20
        assert list(rig.cmd) == [float(r[k]) for k in ["cmd_vx", "cmd_vy", "cmd_wz"]]
        s = rig.states[-1]
        assert [s[0], s[1], s[-1], s[12]] == [
            float(r[k]) for k in ["x", "y", "yaw", "gyro_z"]
        ]
        assert not rig.hit
        if 100 <= i < 150:
            q, x, y, z = s[3:7]
            v = (
                (1 - 2 * (y * y + z * z)) * s[7]
                + 2 * (x * y + q * z) * s[8]
                + 2 * (x * z - q * y) * s[9]
            )
            assert abs(v - float(r["body_vx"])) < 1e-10
            total += v
    assert rig.monitor.stop and abs(total / 50 - float(summary["body_vx"])) < 1e-10
    assert summary["steady"] == "True" and all(
        summary[k] == "0"
        for k in [
            "contacts",
            "saturated_torque",
            "saturated_obs",
            "saturated_action",
            "brake_clips",
        ]
    )
    assert (
        abs(
            math.dist(rig.states[160][:2], rig.states[310][:2])
            - float(summary["distance"])
        )
        < 1e-10
    )
    return summary["name"] + " PASS 350 steps"


if __name__ == "__main__":
    cases = read("summary")
    assert len(cases) == 5
    with ProcessPoolExecutor(5) as pool:
        for mark in pool.map(trial, cases):
            print(mark)
