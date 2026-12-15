"""Reconcile every segment with wire packets and audit the only forward-yaw motion."""

import csv
import gzip
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

from readback import OUT, decode, dtype, sha
from segments import segment
from s2r_transfer.sessions import FIELDS, NAMES, TOPICS


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_split():
    sample = np.zeros(7, dtype=dtype)
    sample["v"][:, 0] = [1, 1, 1, -1, -1, -1, 0]
    sample["board"] = [0, 50, 150, 251, 252, 251, 261]
    sample["board"] *= 1_000_000
    found = list(segment(sample, np.array(["", "", "", "", "a", "a", "a"])))
    assert found == [
        (0, 3, 2, "前进"),
        (3, 4, 4, "后退"),
        (4, 5, 4, "后退"),
        (5, 6, 6, "后退"),
    ]
    print("PASS board segmentation at gap, reversal, regression and clip label")


def verify():
    data = read("segments")
    with np.load(OUT / "arbitration.npz", allow_pickle=False) as npz:
        assert len(npz.files) == 7 and sum(len(npz[k]) for k in npz.files) == 529710
        for name, a in npz.items():
            t = a["board"]
            v = a["v"]
            hits = np.zeros(len(a), int)
            assert np.all(np.diff(t) > 0)
            for r in data:
                if r["session"] != name:
                    continue
                assert r["bounded"] == "1"
                i, j = t.searchsorted(
                    [int(r["board_start_ns"]), int(r["board_end_ns"])]
                )
                assert (
                    j - i == int(r["packets"])
                    and np.diff(t[i : j + 1]).max() <= 100_000_000
                )
                assert (
                    np.sign(v[i:j])
                    == [int(r[k]) for k in ("sign_x", "sign_y", "sign_yaw")]
                ).all()
                hits[i:j] += 1
            assert np.array_equal(hits, np.any(v != 0, axis=1))
    assert sum(int(x["packets"]) for x in data) == 5888
    print("PASS 529710 requests, 5888 active records, covered once each by 94 segments")
    [r] = [z for z in data if int(z["sign_x"]) and int(z["sign_yaw"])]
    p = r["path"]
    assert sha(Path(p)) == next(x["sha256"] for x in read("shards") if x["path"] == p)
    a, b = int(r["board_start_ns"]), int(r["board_end_ns"])
    rows = defaultdict(list)
    with gzip.open(p, "rb") as f:
        for i, line in enumerate(f, 1):
            _, h, topic, s = json.loads(line)
            if topic not in TOPICS:
                continue
            k = TOPICS[topic]
            t, v = decode(k, bytes.fromhex(s))
            if a - 100_000_000 <= t < b + 100_000_000:
                rows[k].append((i, t, v))
    raw = dict(
        window_board_ns=np.array([a, b]),
        joint_names=NAMES,
        source=p,
        wire_sha256=sha(Path(p)),
    )
    for k in ("cmd", "imu", "target", "state"):
        lineno, t, x = map(np.asarray, zip(*rows[k]))
        mask = (t >= a) & (t < b)
        expect, limit = {
            "cmd": (21, 50),
            "imu": (132, 10),
            "state": (330, 4),
            "target": (330, 4),
        }[k]
        assert mask.sum() == expect and t[0] < a and t[-1] > b
        gap = np.diff(t)
        assert gap.min() > 0 and gap.max() <= limit * 1_000_000
        raw[k + "_board_ns"] = t
        raw[k + "_source_line"] = lineno
        raw[k] = x
        raw[k + "_fields"] = FIELDS[k].split()
        print(k, mask.sum(), "peak board interval ms incl ±100ms", gap.max() / 1e6)
    assert np.all(np.diff(raw["target"][:, :, 6], axis=0) % 200 == 1)
    assert not np.any(raw["state"][:, :, 6])
    q = raw["imu"][:, 6:10]
    x, y, z, w = (q / np.linalg.norm(q, axis=1)[:, None]).T
    h = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    dh = np.rad2deg(np.diff(np.interp([0, b - a], raw["imu_board_ns"] - a, h)))[0]
    print("Interpolated IMU yaw degrees (diagnostic only)", dh)
    np.savez_compressed(OUT / "forward_right.npz", **raw)
    with np.load(OUT / "forward_right.npz", allow_pickle=False) as saved:
        assert all(np.array_equal(saved[k], v) for k, v in raw.items())
    print(
        "PASS telemetry inter-arrival, MIT heartbeat, 16 motor error codes and NPZ readback"
    )


if __name__ == "__main__":
    test_split()
    verify()
