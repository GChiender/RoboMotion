#!/usr/bin/python3
"""Generate two clearly labeled synthetic sessions and replay raw packets through the normal CLI."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MOTION = ROOT / "Tools/p30w_motion"
sys.path.insert(0, str(MOTION))
from prepare import NAMES, STATE, TARGET, TOPICS, TYPES

URDF = (
    ROOT
    / "实验/P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_assets/robot/P30W/C0/HW0D3/p30w_c0_hw0d3.urdf"
)
SIM = os.environ.get("P30_SIM_PYTHON", str(Path.home() / "miniconda3/envs/p30-sim2sim/bin/python"))
NS = 1_000_000
CLOCKS = {
    "synthetic_train": (7_000_000_000_000, 6_000_000_000_000, 1_780_000_000_000_000_000),
    "synthetic_holdout": (9_000_000_000_000, 8_000_000_000_000, 1_790_000_000_000_000_000),
}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def packet(stream, send, mono, wall, sequence, rows, i):
    topic = next(k for k, name in TOPICS.items() if stream == name)
    msg = TYPES[topic]()
    msg.schema_version = 1
    msg.send_time_ns = send
    if stream in ("state", "target"):
        msg.joint_num = 16
        msg.joint_name = NAMES
        fields = STATE if stream == "state" else TARGET
        if stream == "state":
            data = [rows["q"][i], rows["dq"][i], rows["tau"][i], [25] * 16, [25] * 16, [4096] * 16, [0] * 16]
        else:
            data = list(rows["issued"][i].T)
        for field, val in zip(fields, [*data, [sequence % 120] * 16]):
            setattr(msg, field, list(val))
    elif stream == "imu":
        imu = iter(rows["imu"][i])
        for child, axes in (
            (msg.acceleration, "xyz"),
            (msg.angular_velocity, "xyz"),
            (msg.quaternion, "xyzw"),
        ):
            child.schema_version = 1
            child.send_time_ns = send
            for a in axes:
                setattr(child, a, next(imu))
    return json.dumps([wall, mono, topic, msg.encode().hex()], separators=(",", ":")).encode() + b"\n"


def create_session(folder, name, stages, urdf_hash, motion):
    session = folder / name
    (session / "raw").mkdir(parents=True)
    board, host, unix = CLOCKS[name]
    opts = dict(pre_ms=100, post_ms=154, group_ms=30)
    dump(
        session / "session.json",
        dict(
            source_kind="synthetic",
            session_id=name,
            device="P30W-C0-HW0D3",
            transport="offline_simulation",
            event="session_start",
            boot_id=f"independent-simulated-capture-{name}",
            host_mono_ns=host,
            host_unix_ns=unix,
            urdf=str(URDF),
            urdf_sha256=urdf_hash,
            command_events=opts,
        ),
    )
    episodes = sorted(stages.glob("*.npz"))
    for j, path in enumerate(episodes):
        with np.load(path, allow_pickle=False) as source:
            rows = {k: source[k] for k in source.files}
        with (
            (session / "raw" / f"{j + 1:06}.jsonl.gz").open("xb") as sink,
            gzip.GzipFile(fileobj=sink, mode="wb", mtime=0) as fp,
        ):
            for i, ms in enumerate(rows["t"].tolist()):
                elapsed = (j * 1000 + ms) * NS
                for offset, stream in enumerate(("imu", "target", "state", "cmd")):
                    if stream == "imu" and ms % 4 or stream == "cmd" and ms % 20:
                        continue
                    arrival = elapsed + offset * 1000
                    fp.write(packet(stream, board + elapsed, host + arrival, unix + arrival, i, rows, i))
    end = elapsed + 4000
    dump(session / "capture.json", {"state": "stopped", "closed_segments": len(episodes)})
    with (session / "events.jsonl").open("x") as f:
        for label, delta in (("capture_start", 0), ("capture_stop", end)):
            f.write(
                json.dumps(dict(event=label, host_mono_ns=host + delta, host_unix_ns=unix + delta)) + "\n"
            )
    subprocess.run([str(motion), "compare", str(session), "--command-events"], check=True)


def main(folder, motion):
    folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        subprocess.run([SIM, str(HERE / "oracle.py"), str(stage)], check=True)
        shutil.copyfile(stage / "truth.json", folder / "truth.json")
        for name in CLOCKS:
            create_session(folder, name, stage / name, hashlib.sha256(URDF.read_bytes()).hexdigest(), motion)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--motion", type=Path, default=MOTION / "motion")
    args = p.parse_args()
    main(args.output.resolve(), args.motion.resolve())
