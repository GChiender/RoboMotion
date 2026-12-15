"""Audit a sealed P30W session locally, using V4L2 JPEG, immutable SQLite and raw IMU v1."""

import argparse
import bisect
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import struct

import cv2
import numpy as np


def sequence_gaps(rows):
    return [
        (a["sequence"], b["sequence"])
        for a, b in zip(rows, rows[1:])
        if a["camera_epoch"] == b["camera_epoch"]
        and b["sequence"] != (a["sequence"] + 1) % (2**32)
    ]


def nearest_deltas(times, refs):
    if not refs or any(b <= a for a, b in zip(refs, refs[1:])):
        raise ValueError("Need monotone reference timestamps")
    deltas = []
    for t in times:
        i = bisect.bisect_left(refs, t)
        deltas.append(min(abs(refs[k] - t) for k in [i - 1, i] if 0 <= k < len(refs)))
    return deltas


def time_windows(lo, hi):
    if hi <= lo:
        raise ValueError("Camera timestamps do not overlap")
    ranges = [("common", lo)]
    if hi - lo >= 60 * 10**9:
        ranges.append(("final_60s", hi - 60 * 10**9))
    return ranges


def main(S):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    V = S / "同步影像"
    D = V / "时间对齐"
    P = D / "逐帧IMU.sqlite3"

    def r(p):
        return json.loads(p.read_bytes())

    c = r(S / "capture.json")
    assert c["state"] == "completed" and not list(S.glob("raw/*.partial"))
    assert (
        not Path(str(P) + "-wal").exists() or Path(str(P) + "-wal").stat().st_size == 0
    )
    summary = r(D / "实时核对.json")
    assert (
        summary["checked_host_unix_ns"] >= c["stop_unix_ns"]
        and summary["imu_closed_shards"] == c["closed_segments"]
    )
    db = sqlite3.connect(P.as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    result = {
        "session": str(S),
        "done": c["reason"],
        "capture_id": r(S / "session.json")["capture_id"],
        "sha256": {},
        "camera": {},
        "empty_buffers": db.execute(
            "select count(*) from empty_frame_records"
        ).fetchone()[0],
    }

    def digest(p):
        result["sha256"][str(p.relative_to(S))] = hashlib.sha256(
            p.read_bytes()
        ).hexdigest()

    digest(P)
    imus = {}
    for shard in sorted((S / "raw").glob("*.jsonl.gz")):
        digest(shard)
        with gzip.open(shard, "rb") as stream:
            for n, line in enumerate(stream, 1):
                if b'"latentos/imu"' not in line[:150]:
                    continue
                wall, mono, topic, wire = json.loads(line)
                raw = bytes.fromhex(wire)
                t, t1, a, b, d, t2, e, f, g, t3, h, i, j, k = struct.unpack_from(
                    "<q x q3d x q3d x q4d", raw, 17
                )
                assert len(raw) == 132 and raw[:5] == b"LOCD\x01" and raw[16] == 1
                assert t == t1 == t2 == t3 and topic == "latentos/imu"
                imus[(shard.name, n)] = (t, a, b, d, e, f, g, h, i, j, k)
    T = [z[0] for z in imus.values()]
    result.update(
        imu_raw_count=len(T),
        imu_coverage_ns=[min(T), max(T)],
        imu_max_interval_ms=max(np.diff(T)) / 1e6,
    )
    assert (
        len(T)
        == c["frames"]["latentos/imu"]
        == db.execute("select count(*) from imu").fetchone()[0]
        and min(np.diff(T)) > 0
    )
    cv2.setNumThreads(1)

    def stats(v):
        if not len(v):
            return {}
        return {
            lbl: round(float(val) / 1e6, 6)
            for lbl, val in zip(
                ["min", "median", "p95", "max"], np.percentile(v, [0, 50, 95, 100])
            )
        }

    allrows = {}
    for name in ["video0", "video2"]:
        video = V / name
        events = [
            json.loads(line)
            for line in (video / "events.jsonl").read_text().splitlines()
        ]
        rows = list(
            db.execute(
                "SELECT * FROM frame_imu_board WHERE camera=? ORDER BY mjpg_file,offset_bytes",
                (name,),
            )
        )
        assert (
            len(rows) == summary["cameras"][name]["indexed"]
            and len(rows) > 1
            and not any(z["match_status"] == "pending" for z in rows)
        )
        allrows[name] = rows
        entries = {(z["mjpg_file"], z["offset_bytes"]): z for z in rows}
        dims = Counter()
        failure = []
        decoded = paired = full = badflags = 0
        images = set()
        files = sorted(video.glob("*.mjpg"))
        assert [p.stem for p in files] == sorted(
            p.stem for p in video.glob("[0-9]*.jsonl")
        )
        for src in files:
            idx = src.with_suffix(".jsonl")
            digest(src)
            digest(idx)
            with src.open("rb") as fp:
                for num, line in enumerate(idx.read_bytes().splitlines(), 1):
                    q = json.loads(line)
                    assert q["offset_bytes"] == fp.tell()
                    b = fp.read(q["length_bytes"])
                    assert len(b) == q["length_bytes"]
                    if not len(b):
                        continue
                    z = entries.pop((str(src.relative_to(V)), q["offset_bytes"]))
                    assert (
                        json.loads(z["metadata_json"]) == q
                        and z["board_unix_ns"]
                        == q["v4l2_mono_ns"] + q["clock_offset_ns"]
                    )
                    full += 1
                    try:
                        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
                    except cv2.error:
                        im = None
                    if (
                        im is None
                        or not b.startswith(bytes.fromhex("ffd8"))
                        or bytes.fromhex("ffd9") not in b
                    ):
                        failure.append([src.name, num])
                    else:
                        decoded += 1
                        dims[str(im.shape)] += 1
                        images.add(hashlib.sha256(b).digest())
                    if q["v4l2_flags"] & 0x40:
                        badflags += 1
                    if z["board_match_status"] in ("matched", "matched_host_jitter"):
                        t = z["board_unix_ns"]
                        val = imus[
                            (z["board_nearest_raw_shard"], z["board_nearest_raw_line"])
                        ]
                        assert (
                            val[0] == z["board_nearest_imu_ns"]
                            and val[0] - t == z["board_nearest_minus_frame_ns"]
                        )
                        assert (
                            tuple(
                                z["board_" + key]
                                for key in "ax ay az wx wy wz qx qy qz qw".split()
                            )
                            == val[1:]
                        )
                        a, b1 = (
                            T[bisect.bisect_right(T, t) - 1],
                            T[bisect.bisect_left(T, t)],
                        )
                        assert (a, b1) == (
                            z["previous_imu_ns"],
                            z["next_imu_ns"],
                        ) and abs(val[0] - t) == min(t - a, b1 - t)
                        paired += 1
                assert fp.tell() == src.stat().st_size
        assert not entries
        times = [z["board_unix_ns"] for z in rows]
        assert all(b > a for a, b in zip(times, times[1:]))
        gaps = sequence_gaps(rows)
        result["camera"][name] = dict(
            segments=len(files),
            frames=full,
            decoded=decoded,
            distinct_JPEG=len(images),
            bytes=sum(p.stat().st_size for p in files),
            dims=dims,
            decode_error=failure,
            flags_error=badflags,
            events=Counter(z["event"] for z in events),
            boots=list(set(z["boot_id"] for z in rows)),
            epochs=Counter(z["camera_epoch"] for z in rows),
            seq_ends=[rows[0]["sequence"], rows[-1]["sequence"]],
            seq_gaps=gaps,
            seq_lost=sum(
                (b - a - 1) % (2**32) for a, b in gaps if 0 < (b - a) % (2**32) < 2**31
            ),
            strict=Counter(z["match_status"] for z in rows),
            board=Counter(z["board_match_status"] for z in rows),
            independently_verified_raw_imu=paired,
            time_ns=[times[0], times[-1]],
            span_s=(times[-1] - times[0]) / 1e9,
            fps=(len(times) - 1) * 1e9 / (times[-1] - times[0]),
            frame_period_ms=stats(np.diff(times)),
            nearest_abs_ms=stats(
                [
                    abs(z["board_nearest_minus_frame_ns"])
                    for z in rows
                    if z["board_nearest_minus_frame_ns"] is not None
                ]
            ),
            unmatched=[
                (z["sequence"], z["board_match_status"], z["review_reason"])
                for z in rows
                if z["board_nearest_minus_frame_ns"] is None
            ][:12],
        )
    assert len({z["boot_id"] for rows in allrows.values() for z in rows}) == 1
    lo = max(rows[0]["board_unix_ns"] for rows in allrows.values())
    hi = min(rows[-1]["board_unix_ns"] for rows in allrows.values())
    for label, start in time_windows(lo, hi):
        result[label] = {"time_ns": [start, hi], "seconds": (hi - start) / 1e9}
        for name, rows in allrows.items():
            sub = [z for z in rows if start <= z["board_unix_ns"] <= hi]
            result[label][name] = dict(
                n=len(sub),
                sequence=[sub[0]["sequence"], sub[-1]["sequence"]],
                board=Counter(z["board_match_status"] for z in sub),
                max_frame_gap_ms=max(
                    np.diff([z["board_unix_ns"] for z in sub]), default=0
                )
                / 1e6,
                nearest_abs_ms=stats(
                    [
                        abs(z["board_nearest_minus_frame_ns"])
                        for z in sub
                        if z["board_nearest_minus_frame_ns"] is not None
                    ]
                ),
            )
    for name, rows in allrows.items():
        result["camera"][name]["non_strict_details"] = [
            {
                k: z[k]
                for k in (
                    "sequence",
                    "board_unix_ns",
                    "match_status",
                    "board_match_status",
                    "review_reason",
                    "previous_imu_ns",
                    "next_imu_ns",
                    "imu_board_interval_ns",
                    "imu_host_interval_ns",
                    "previous_imu_shard",
                    "previous_imu_line",
                    "next_imu_shard",
                    "next_imu_line",
                )
            }
            for z in rows
            if z["match_status"] != "matched"
        ]
        result["camera"][name]["intervals_over_150ms"] = [
            (
                z["sequence"],
                y["sequence"],
                (y["board_unix_ns"] - z["board_unix_ns"]) / 1e6,
            )
            for z, y in zip(rows, rows[1:])
            if (y["board_unix_ns"] - z["board_unix_ns"]) > 150000000
        ]
        result["camera"][name]["first_frame_board_dequeue_latency_ms"] = (
            json.loads(rows[0]["metadata_json"])["board_dequeue_mono_ns"]
            - rows[0]["v4l2_mono_ns"]
        ) / 1e6
    for camera, other in [("video0", "video2"), ("video2", "video0")]:
        refs = [z["board_unix_ns"] for z in allrows[other]]
        for label, start in time_windows(lo, hi):
            times = [
                z["board_unix_ns"]
                for z in allrows[camera]
                if start <= z["board_unix_ns"] <= hi
            ]
            result[label][camera + "_to_nearest_" + other + "_abs_ms"] = stats(
                nearest_deltas(times, refs)
            )
    result["all_imu_intervals_over_10ms"] = [
        dict(
            previous=a,
            next=b,
            interval_ms=(b - a) / 1e6,
            from_common_start_s=(a - lo) / 1e9,
        )
        for a, b in zip(T, T[1:])
        if b - a > 10000000
    ]
    result["time_basis"] = (
        "V4L2 board_unix_ns vs raw IMU send_time_ns, not measured physical trigger delta. Absolute statistics use linear percentiles. All source files opened read-only. JPEG decode by OpenCV."
    )
    result["raw_to_imu_checks"] = (
        "Each board match: raw shard/line, payload timestamp and three sub-timestamps, exact 10 components, preceding/following publications and nearest delta. Common interval is endpoint overlap, not a no-gap guarantee."
    )
    db.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    main(parser.parse_args().session.resolve(strict=True))
