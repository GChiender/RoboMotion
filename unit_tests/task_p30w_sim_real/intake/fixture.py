"""SR10. Offline synthetic closed capture from one pinned old A2 group."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import heapq
import io
import json
from pathlib import Path
import sys
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Tools/p30w_motion"))
try:
    import capture
    import prepare
finally:
    sys.path.pop(0)

DONOR = "5f8fa3739b2ce7965c5d58d29752b9a4d69fe9545c8fdc2a50a2f7485f1faa6d"
MS = 1_000_000
BOARD = 1_800_000_000_000_000_000
MONO = 60_000_000_000
RISE, HOLD, SIT, RELEASE = 0, 9004, 10200, 16984  # A2 offsets on a 2 ms grid
EXTRA, PAD, CYCLE = 4000, 2500, 25990
TOPIC = {prepare.TOPICS[t]: t for t in capture.REQUIRED}


def donor_indices(kind, period):
    # Copy complete frames, preserving phase across all three clocks. Loop only
    # interior portions of the hold and quiet unloaded shoulders.
    rel = np.arange(0, CYCLE, period) - PAD
    old = rel.copy()
    splice = HOLD + 800
    inside = (rel >= splice) & (rel < splice + EXTRA)
    old[inside] = splice - 500 + (rel[inside] - splice) % 500
    old[rel >= splice + EXTRA] -= EXTRA
    pre, post = old < -700, old >= RELEASE + 1200
    old[pre] = -700 + (old[pre] + 700) % 400
    old[post] = RELEASE + 800 + (old[post] - RELEASE - 1200) % 400
    if kind == "state":
        # First two samples after the position command reaches its plateau
        # still exceed the fixture's quiet threshold. Copy settled samples
        # 4 ms later until the first loop, without clipping any joint value.
        old[(rel >= HOLD) & (rel < splice)] += 4
    return np.tile(old // period, 5)


def synthesize(source):
    source = Path(source) / "输入"
    donor = json.loads((source / "A.json").read_bytes())
    data = (source / "A.npz").read_bytes()
    if sha256(data).hexdigest() != DONOR or donor["native_sha256"] != DONOR:
        raise ValueError("Unexpected A2 donor SHA-256")
    if sha256(Path(donor["urdf"]).read_bytes()).hexdigest() != donor["urdf_sha256"]:
        raise ValueError("URDF SHA-256 mismatch")
    anchor = 1_796_983_185_949_784_095
    if donor["anchors"][1] != anchor:
        raise ValueError("Unexpected A2 anchor")
    streams = {}
    with np.load(io.BytesIO(data), allow_pickle=False) as w:
        if w["joint_names"].tolist() != prepare.NAMES or tuple(w["target_fields"]) != prepare.TARGET:
            raise ValueError("Unexpected A2 schema")
        state = np.stack([w[k] for k in ("q", "dq", "tau", *prepare.STATE[3:])], axis=2)
        for kind, period, ts, frames in (
            ("target", 2, w["raw_target_send_ns"], w["raw_target"]),
            ("state", 2, w["send_ns"], state),
            ("imu", 5, w["raw_imu_send_ns"], w["raw_imu"]),
        ):
            first = ts.searchsorted(anchor)
            phase = int(ts[first]) - anchor
            sampled = frames[first + donor_indices(kind, period)]
            index = np.arange(len(sampled), dtype=np.int64)
            times = BOARD + phase + index * (period * MS)
            if kind != "imu":
                sampled[:, :, -1] = (index % 200)[:, None]
            streams[kind] = times, sampled
    meta = dict(
        event="session_start", host_unix_ns=BOARD, host_mono_ns=MONO,
        boot_id=str(uuid.uuid4()), capture_id=uuid.uuid4().hex, device="P30W-C0-HW0D3",
        source_kind="synthetic", synthetic=True, eligible_for_validation=False,
        capture_only=False, transport="offline_fixture", urdf=donor["urdf"],
        urdf_sha256=donor["urdf_sha256"], donor_sha256=DONOR,
        donor_capture_id=donor["capture_id"], donor_anchor_ns=anchor,
        description="仅供软件联调。A2 重复五次，静立中段循环增补 4 秒，阻尼前后补齐，"
                    "静立前 800 ms 反馈取后移 4 ms 的原样本。合成时钟和心跳。禁止作为实测、标定或独立验证。",
    )
    return meta, streams


def encode(kind, stamp, row):
    msg = prepare.TYPES[TOPIC[kind]]()
    msg.schema_version = msg.SCHEMA_VERSION
    msg.send_time_ns = stamp
    if kind == "imu":
        for part, axes, data in (
            (msg.acceleration, "xyz", row[:3]),
            (msg.angular_velocity, "xyz", row[3:6]),
            (msg.quaternion, "xyzw", row[6:]),
        ):
            part.schema_version = part.SCHEMA_VERSION
            part.send_time_ns = stamp
            for axis, value in zip(axes, data):
                setattr(part, axis, float(value))
    else:
        msg.joint_num, msg.joint_name = 16, prepare.NAMES
        fields = prepare.STATE if kind == "state" else prepare.TARGET
        floats = 3 if kind == "state" else 6
        for i, (field, col) in enumerate(zip(fields, row.T)):
            setattr(msg, field, col.tolist() if i < floats else col.astype(int).tolist())
    return msg.encode()


def rows(kind, stream):
    for stamp, data in zip(*stream):
        yield int(stamp), kind, data


def write(out, meta, streams):
    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=False)
    with capture.writer_lock(out), redirect_stdout(io.StringIO()):
        (out / "session.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        rec = capture.Recording(out, 7.3, 0.1, clock=lambda: (BOARD, MONO))
        try:
            rec.transport(True, "offline synthetic fixture", BOARD, MONO)
            for stamp, kind, data in heapq.merge(*(rows(k, v) for k, v in streams.items())):
                wall = stamp + MS
                mono = MONO + wall - BOARD
                rec.sample(wall, mono, TOPIC[kind], encode(kind, stamp, data))
            if rec.finish("time_limit", wall + MS, mono + MS):
                raise ValueError("Synthetic recording incomplete")
        finally:
            rec.abandon()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write(args.out, *synthesize(args.source))
    print(f"合成闭片，仅供离线软件联调，禁止实机验收。{args.out}")
