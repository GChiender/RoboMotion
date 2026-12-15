"""Inventory P30W yaw-to-zero edges in sealed primary capture shards without opening transport.

Reproduce the saved inventory from the repository root:
  /usr/bin/python3 unit_tests/task_p30w_auto_actions/scan_archive_turn_edges.py \
      --snapshot unit_tests/task_p30w_auto_actions/archive-turn-edge-inventory.json
Without --snapshot, freeze the current list of sealed shards before reading any data.
The equivalent command prints its JSON result to stdout. Growing *.partial files,
copied action clips and directed telemetry are excluded from this arbiter census.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_data import _motion_codec

ROOT = Path.home() / "Workspace/RoboDog/实验/P30W_运动采集"
REFERENCE = "步控_20261212T022002_376950376Z/自动补录/原地左转60度_002/停稳独立复核_0.18.json"
TOPIC = "latentos/mc/se2_velocity_command"
ROW = struct.Struct("<qqddd")
DTYPE = np.dtype([(field, "<i8" if field in ("board", "host") else "<f8")
                  for field in ("board", "host", "x", "y", "yaw")])
GAP_NS = 100_000_000
MIN_DRIVE_NS = 200_000_000
MIN_ZERO_NS = 500_000_000


def extract(path):
    """Find only full JSON lines of the named topic, validate and decode their native packets."""
    compressed = path.read_bytes()
    buf = gzip.decompress(compressed)
    key = ('"' + TOPIC + '"').encode()
    pos = 0
    rows = bytearray()
    codec = _motion_codec()
    while True:
        i = buf.find(key, pos)
        if i < 0:
            break
        end = buf.find(b'\n', i)
        if end < 0:
            raise ValueError(f"Unterminated sealed capture row in {path}")
        _, host, topic, wire = json.loads(buf[buf.rfind(b'\n', 0, i) + 1:end])
        payload = io.BytesIO(bytes.fromhex(wire))
        msg = codec.decode(payload)
        if (topic != TOPIC or type(host) is not int or host <= 0 or msg.send_time_ns <= 0
                or msg.schema_version != codec.SCHEMA_VERSION or payload.read(1)
                or not all(map(math.isfinite, (msg.x, msg.y, msg.yaw)))):
            raise ValueError(f"Invalid selected velocity packet in {path}")
        rows.extend(ROW.pack(msg.send_time_ns, host, msg.x, msg.y, msg.yaw))
        pos = end + 1
    return hashlib.sha256(compressed).hexdigest(), rows


def segments(labels, broken):
    cuts = np.r_[0, np.flatnonzero((labels[1:] != labels[:-1]) | broken) + 1, len(labels)]
    return list(zip(cuts, cuts[1:]))


def window(rows):
    return dict(first_board_ns=int(rows[0]["board"]), last_board_ns=int(rows[-1]["board"]),
                first_host_mono_ns=int(rows[0]["host"]), last_host_mono_ns=int(rows[-1]["host"]),
                samples=len(rows), span_s=float((rows[-1]["board"] - rows[0]["board"]) / 1e9),
                min_yaw=float(rows["yaw"].min()), max_yaw=float(rows["yaw"].max()))


def classify(rows, reference):
    if not len(rows):
        return dict(frames=0, coverage_within_100ms_s=0, gaps=[], near_rate_intervals=[], stops=[])
    db, dh = np.diff(rows["board"]), np.diff(rows["host"])
    broken = (db <= 0) | (dh < 0) | (db > GAP_NS) | (dh > GAP_NS)
    gaps = [dict(after_board_ns=int(rows[i]["board"]), next_board_ns=int(rows[i + 1]["board"]),
                 board_gap_ms=float(db[i] / 1e6), host_gap_ms=float(dh[i] / 1e6))
            for i in np.flatnonzero(broken)]
    pure = (abs(rows["x"]) <= .001) & (abs(rows["y"]) <= .001)
    near_rate = pure & (abs(rows["yaw"] - .18) <= .010000000001)
    islands = [window(rows[s:e]) for s, e in segments(near_rate, broken)
               if near_rate[s] and rows[e-1]["board"] - rows[s]["board"] >= MIN_DRIVE_NS]
    zero = pure & (abs(rows["yaw"]) <= .0001)
    labels = np.where(zero, 0, np.where(pure, np.sign(rows["yaw"]), 2))
    runs = segments(labels, broken)
    stops = []
    for (start, edge), (_, end) in zip(runs, runs[1:]):
        if labels[start] not in (-1, 1) or labels[edge] != 0 or broken[edge - 1]:
            continue
        drive, held = rows[start:edge], rows[edge:end]
        if (drive[-1]["board"] - drive[0]["board"] < MIN_DRIVE_NS
                or held[-1]["board"] - held[0]["board"] < MIN_ZERO_NS):
            continue
        last_half_second = drive[drive["board"] >= drive[-1]["board"] - 500_000_000]
        outside = np.flatnonzero(~near_rate[start:edge])
        suffix = drive[outside[-1] + 1 if len(outside) else 0:]
        matching = bool(len(suffix) >= 2 and suffix[-1]["board"] - suffix[0]["board"] >= MIN_DRIVE_NS)
        stops.append(dict(drive=window(drive), zero=window(held), last_yaw=float(drive[-1]["yaw"]),
                          median_yaw_last_500ms=float(np.median(last_half_second["yaw"])),
                          preceding_near_rate=window(suffix) if len(suffix) else None,
                          matched_left_018=matching, calibration_edge=int(held[0]["board"]) == reference))
    return dict(frames=len(rows), time_window=window(rows), coverage_within_100ms_s=float(dh[~broken].sum() / 1e9),
                gaps=gaps, near_rate_intervals=islands, stops=stops)


def indexed_files(root, snapshot):
    if snapshot is None:
        return {p.name: sorted((p / "raw").glob("[0-9]*.jsonl.gz")) for p in sorted(root.glob("步控_*"))
                if (p / "raw").is_dir()}
    return {name: [root / name / "raw" / f"{i:06}.jsonl.gz" for i in range(meta["first_shard"], meta["last_shard"] + 1)
                   if i not in meta["absent_shards"]]
            for name, meta in ((n, v["source"]) for n, v in snapshot["sessions"].items())}


def inventory(root, snapshot, workers):
    review = json.loads((root / REFERENCE).read_text())
    reference_name = Path(REFERENCE).parts[0]
    sessions = {}
    files = indexed_files(root, snapshot)
    with ProcessPoolExecutor(workers) as pool:
        for name, paths in files.items():
            if not paths:
                raise ValueError(f"No sealed primary capture shards in {name}")
            digest = hashlib.sha256()
            data = bytearray()
            for path, (checksum, payload) in zip(paths, pool.map(extract, paths, chunksize=2)):
                digest.update(f"{path.name}\t{checksum}\n".encode())
                data.extend(payload)
            ids = {int(p.name.split(".")[0]) for p in paths}
            src = dict(first_shard=min(ids), last_shard=max(ids), count=len(ids),
                       absent_shards=sorted(set(range(min(ids), max(ids) + 1)) - ids),
                       sha256_of_filename_tab_sha256_lines=digest.hexdigest())
            if snapshot and src != snapshot["sessions"][name]["source"]:
                raise ValueError(f"Original shard inventory changed in {name}")
            reference = review["first_zero_echo_board_ns"] if name == reference_name else None
            sessions[name] = dict(source=src, **classify(np.frombuffer(data, dtype=DTYPE), reference))
    stops = [row for session in sessions.values() for row in session["stops"]]
    return dict(scope="Primary sealed raw shards, independent of action markers. Transport gaps and unsealed tail excluded.",
                command_units="x/y m/s, yaw rad/s. Board edges are selected command timestamps.",
                thresholds=dict(max_abs_x_y=.001, max_abs_yaw_at_zero=.0001, near_yaw=.18, near_tolerance=.01,
                                min_drive_span_s=.2, min_zero_span_s=.5, max_gap_ms_host_or_board=100),
                calibration=dict(path=REFERENCE, run_uuid=review["run_uuid"], zero_board_ns=review["first_zero_echo_board_ns"]),
                total=dict(shards=sum(s["source"]["count"] for s in sessions.values()),
                           frames=sum(s["frames"] for s in sessions.values()), qualified_stops=len(stops),
                           left_stops=sum(s["last_yaw"] > 0 for s in stops),
                           near_rate_stops=sum(s["matched_left_018"] for s in stops),
                           independent_near_rate_stops=sum(s["matched_left_018"] and not s["calibration_edge"] for s in stops)),
                sessions=sessions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--snapshot", type=Path, help="Re-read the exact shard list saved in a prior inventory")
    cli.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = cli.parse_args()
    print(json.dumps(inventory(args.root, json.loads(args.snapshot.read_text()) if args.snapshot else None,
                               args.workers), indent=2, ensure_ascii=False, allow_nan=False))
