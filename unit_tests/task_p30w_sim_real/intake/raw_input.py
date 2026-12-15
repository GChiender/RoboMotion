#!/usr/bin/env python3
"""Decode an already admitted, closed P30W session. No publication or subscriptions.

The caller must check the byte seal and visibility of any new capture first.
This layer deliberately preserves board-clock discontinuities and packet ordering.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Tools/p30w_motion"))
import prepare

OLD_A = Path.home() / "Workspace/RoboDog/实验/P30W_运动采集/步控_20261211T092739_087264209Z"
STREAMS = {name: topic for topic, name in prepare.TOPICS.items() if name in ("state", "imu", "target")}
FIELDS = ("q", "dq", "tau", *prepare.STATE[3:])
SHAPES = {"state": (16, len(FIELDS)), "target": (16, len(prepare.TARGET)), "imu": (10,)}
BLOCK = 1024 * 1024


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def inventory(session):
    raw = session/"raw"
    require(raw.is_dir() and not raw.is_symlink(), "missing or linked raw directory")
    shards = sorted(raw.iterdir())
    require(shards and all(p.name == f"{i:06d}.jsonl.gz" for i, p in enumerate(shards, 1)),
            "missing, unexpected or unclosed raw segment")
    candidates = ["session.json", "capture.json"]
    for name in ("events.jsonl", "tunnel.jsonl", "markers.jsonl", "frozen-input.json"):
        if os.path.lexists(session/name):
            candidates.append(name)
    require(not os.path.lexists(session/"capture.tmp"), "unfinished capture metadata")
    digests = {}
    for p in [session/name for name in candidates] + shards:
        file = p.lstat()
        require(stat.S_ISREG(file.st_mode) and (file.st_nlink == 1 or session == OLD_A),
                f"unexpected link or file type: {p.name}")
        digests[str(p.relative_to(session))] = sha(p)
    if session == OLD_A:
        historical = {name: digest for digest, name in
                      (r.split("  ", 1) for r in (session/"封存校验.sha256").read_text().splitlines())}
        require(all(historical.get(name) == digest for name, digest in digests.items()),
                "legacy capture differs from original checksums")
    return shards, digests


def check_capture(meta, status, session, shards):
    for field in ("capture_id", "device", "urdf_sha256", "urdf", "source_kind"):
        require(isinstance(meta.get(field), str) and meta[field], f"missing {field}")
    require(not {"parent_session", "parent_capture_id"}.intersection(meta), "child recording")
    if meta["source_kind"] == "real":
        require((session == OLD_A and meta["capture_id"] == "30296c7b8cda44bfb0418b586a2fd281")
                or meta.get("capture_only") is True, "expected capture_only mother session")
        require((session/"events.jsonl").exists() and (session/"tunnel.jsonl").exists(),
                "real capture lacks logs")
    else:
        require(meta["source_kind"] == "synthetic", "unsupported source kind")
    require(status["state"] == "completed" and status.get("ready", False) is False
            and status.get("transport_up", True) is True and not status.get("queue_loss_by_topic")
            and not set(STREAMS.values()).intersection(status.get("missing_topics", []))
            and not set(STREAMS.values()).intersection(status.get("silent_topics", [])),
            "unclean capture shutdown")
    require(type(status["closed_segments"]) is int and len(shards) == status["closed_segments"],
            "wrong segment count")
    frames = status["frames"]
    require(set(frames) <= set(prepare.TYPES) and all(type(n) is int and n >= 0 for n in frames.values())
            and all(frames.get(t, 0) > 0 for t in STREAMS.values()), "invalid capture frame totals")


def logs(session, status):
    known = (session/"events.jsonl").exists()
    for name in ("events.jsonl", "tunnel.jsonl"):
        file = session/name
        if not file.exists():
            continue
        with file.open("rb") as f:
            entries = []
            for line in f:
                require(line.endswith(b"\n"), f"truncated {name}")
                event = json.loads(line)
                require(type(event["host_mono_ns"]) is int and event["host_mono_ns"] > 0,
                        f"invalid timestamp in {name}")
                entries.append(event)
        if name == "events.jsonl":
            require(entries and entries[0]["event"] == "capture_start" and
                    entries[-1]["event"] == "capture_stop" and entries[-1]["state"] == "completed"
                    and all(e["event"] not in ("capture_start", "capture_stop") for e in entries[1:-1]),
                    "missing or mismatched capture lifecycle")
            for key, event in (("start_mono_ns", entries[0]), ("stop_mono_ns", entries[-1])):
                require(key not in status or status[key] == event["host_mono_ns"], f"inconsistent {key}")
            require("reason" not in status or entries[-1].get("reason") == status["reason"],
                    "inconsistent termination reason")
    spans = prepare.intervals(prepare.session_events(session, False))
    require(all(s["end_mono_ns"] is None or s["start_mono_ns"] <= s["end_mono_ns"] for s in spans),
            "negative loss interval")
    return known, spans


def decode_shard(path):
    """One bounded list per stream per shard. Never materialize a session as Python rows."""
    bounds, counts, last_seen = {}, Counter(), {}
    rows = {key: [] for key in STREAMS}
    for order, (key, (send, rx, mono, value)) in enumerate(
            prepare.packets([path], None, None, bounds, counts)):
        last_seen[key] = mono
        if key in rows:
            rows[key].append((send, rx, mono, order, value))
    # packets intentionally ignores unsupported topics and accepts a final line without LF.
    # Require one complete physical record for every decoded packet, including optional SE2.
    lines = 0
    with gzip.open(path, "rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            lines += block.count(b"\n")
            last = block[-1:]
    require(lines and lines == sum(counts.values()) and last == b"\n",
            f"{path.name}: empty, unknown or truncated record")
    parts = {}
    for key, group in rows.items():
        if group:
            send, rx, mono, order, data = map(np.asarray, zip(*group))
            require(data.shape == (len(group), *SHAPES[key]) and np.isfinite(data).all(),
                    f"{path.name}: invalid {key} data")
            parts[key] = send, rx, mono, order, data
    return bounds, counts, last_seen, parts


def batches(shards):
    workers = min(len(shards), os.cpu_count() or 1, 10)
    if len(shards) <= 3 or workers == 1:
        yield from map(decode_shard, shards)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # map returns results in submission order. Bound the queue of completed arrays.
        for i in range(0, len(shards), 2*workers):
            yield from pool.map(decode_shard, shards[i:i+2*workers])


def assemble(shards, status):
    # Allocate each output once. Optional SE2 packets count towards order but have no array.
    w = dict(joint_names=prepare.NAMES, target_fields=prepare.TARGET,
             imu_fields="ax ay az wx wy wz qx qy qz qw".split())
    total, seen = Counter(), {}
    first, previous = None, status.get("start_mono_ns", 0)
    for index, (bounds, counts, last_seen, parts) in enumerate(batches(shards), 1):
        require(bounds["first_closed_mono_ns"] >= previous, "host monotonic clock regressed between shards")
        if first is None:
            first = bounds["first_closed_mono_ns"]
        previous = bounds["last_closed_mono_ns"]
        seen.update({topic: last_seen[k] for topic, k in prepare.TOPICS.items() if k in last_seen})
        for key, (send, rx, mono, order, data) in parts.items():
            topic = STREAMS[key]
            size = status["frames"][topic]
            a = total[topic]
            require(a + len(send) <= size, f"too many {topic} frames")
            dest = slice(a, a + len(send))
            prefix = "" if key == "state" else "raw_"+key+"_"
            label = prefix or "state_"
            cols = {prefix+"send_ns": send, prefix+"rx_ns": rx, prefix+"mono_ns": mono,
                    label+"order": order+sum(total.values()), label+"shard": np.full(len(send), index, np.int32)}
            if key == "state":
                cols.update({name: data[:, :, j] for j, name in enumerate(FIELDS)})
            else:
                cols["raw_"+key] = data
            for name, values in cols.items():
                if a == 0:
                    w[name] = np.empty((size, *values.shape[1:]), dtype=values.dtype)
                w[name][dest] = values
        total.update(counts)
    require(total == Counter(status["frames"]), "packet counts differ from capture.json")
    require(previous <= status.get("stop_mono_ns", previous), "packets after stop")
    require(all(seen.get(t) == v for t,v in status.get("last_seen_mono_ns", {}).items()),
            "last packet times differ from capture.json")
    return w, first, previous


def ingest(session, out):
    session, out = Path(session), Path(out)
    require(session.is_absolute() and session == session.resolve(strict=True), "noncanonical input")
    if os.path.lexists(out):
        raise FileExistsError(out)
    require(session not in out.resolve().parents, "output inside source")
    shards, digests = inventory(session)
    meta = json.loads((session/"session.json").read_bytes())
    status = json.loads((session/"capture.json").read_bytes())
    check_capture(meta, status, session, shards)
    known, intervals = logs(session, status)
    w, first, last = assemble(shards, status)
    require(inventory(session) == (shards, digests), "input changed during decoding")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    native = out/"native.npz"
    with native.open("xb") as f:
        np.savez(f, **w)
    record = {k: meta[k] for k in ("capture_id", "device", "source_kind", "urdf", "urdf_sha256")}
    record.update(session=str(session), closed_segments=len(shards), frames=status["frames"],
                  sha256=digests, native_sha256=sha(native), first_closed_mono_ns=first,
                  last_closed_mono_ns=last, intervals_known=known, intervals=intervals)
    with (out/"source.json").open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    source = ingest(options.session, options.out)
    print(source["capture_id"], source["frames"], source["native_sha256"])
