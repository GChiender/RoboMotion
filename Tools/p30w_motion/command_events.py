"""Offline MIT command transitions and byte-exact windows over closed capture shards."""

import gzip
import io
import json
import math
import sqlite3
import tempfile
from collections import Counter
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path

import numpy as np
from prepare import (
    DEVICE_LIMIT_MS,
    HOST_LIMIT_MS,
    MILLION,
    NAMES,
    STATE,
    TARGET,
    TOPICS,
    TYPES,
    plain,
    values,
)

BLOCK_NS = 250 * MILLION
MAX_GROUP_NS = 5000 * MILLION
DEADBAND = 1e-6
SHAPES = {"state": (16, 8), "target": (16, 7), "imu": (10,), "cmd": (3,)}
BETWEEN_PACKETS = {
    "device_publish_gap",
    "host_receive_gap",
    "device_clock_nonincreasing",
    "stream_missing_tail",
}
FREEZE = "unchanged_imu_values_candidate"
BASELINE = "mit_baseline_after_gap"
INF = (1 << 63) - 1


def write_line(file, obj):
    file.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def read_lines(file):
    for line in file:
        yield json.loads(line)


def decoded(topic, wire):
    buf = io.BytesIO(bytes.fromhex(wire))
    packet = TYPES[topic].decode(buf)
    if buf.read(1) or packet.schema_version != packet.SCHEMA_VERSION or packet.send_time_ns <= 0:
        raise ValueError(f"Unsupported or damaged {topic} payload")
    val = np.asarray(values(TOPICS[topic], plain(packet)), dtype=np.float64)
    if not np.isfinite(val).all():
        raise ValueError(f"Non-finite data in {topic}")
    return packet.send_time_ns, val


def raw_rows(paths, lo, hi):
    for path in paths:
        with gzip.open(path, "rb") as src:
            for line in src:
                row = json.loads(line)
                if lo <= row[1] < hi:
                    yield row, line
                elif row[1] >= hi:
                    return


def add_gap(db, gap):
    db.execute(
        "INSERT INTO gaps VALUES (?,?,?,?,?)",
        (gap["start_mono_ns"], gap["end_mono_ns"], gap["stream"], gap["kind"], json.dumps(gap)),
    )


def index_gaps(db, path):
    # Long recordings can have many disordered, overlapping loss notices. Sort on disk.
    db.execute("CREATE TABLE gaps(lo INTEGER, hi INTEGER, stream TEXT, kind TEXT, detail TEXT)")
    db.execute("CREATE INDEX gap_time ON gaps(lo)")
    db.execute("CREATE INDEX gap_freeze ON gaps(kind,lo)")
    with path.open() as fp:
        for g in read_lines(fp):
            g["stream"] = g.get("stream") or TOPICS.get(g.get("topic"))
            if g["kind"].startswith("unchanged_imu_values_") and g.get("start_mono_ns") is None:
                raise ValueError("IMU freeze lacks a host-clock boundary; prepare this recording again")
            if g["kind"] == "unchanged_imu_values_end":
                db.execute(
                    "UPDATE gaps SET hi=? WHERE kind=? AND lo=?",
                    (g["end_mono_ns"], FREEZE, g["start_mono_ns"]),
                )
                continue
            if g.get("start_mono_ns") is None:
                continue
            g.setdefault("end_mono_ns", None)
            add_gap(db, g)
    # A cut in prepare ends the sensor comparison run. An open candidate extends through
    # its last observed run, and is assessed anew after the cut.
    db.execute(
        """UPDATE gaps AS f SET hi=(
        SELECT min(g.lo) FROM gaps g WHERE g.lo > json_extract(f.detail,'$.detected_mono_ns')
        AND g.kind != ? AND (g.stream IS NULL OR g.stream != 'cmd'))
        WHERE f.kind=? AND f.hi IS NULL""",
        (FREEZE, FREEZE),
    )


def ordered_gaps(db, only_target=False):
    query = "SELECT detail,hi FROM gaps"
    if only_target:
        query += " WHERE (stream IS NULL OR stream='target') AND kind != ?"
    for detail, hi in db.execute(query + " ORDER BY lo,rowid", (BASELINE,) if only_target else ()):
        gap = json.loads(detail)
        gap["end_mono_ns"] = hi
        yield gap


def mask_start(g):
    # The older endpoint of a measured inter-publication gap is a real observation.
    return g["start_mono_ns"] + int(g["kind"] in BETWEEN_PACKETS or g["kind"] == "recording_interrupted")


class GapSweep:
    """Sequential interval queries with memory limited to the current overlapping gaps."""

    def __init__(self, records):
        self.records = iter(records)
        self.next = next(self.records, None)
        self.active = []
        self.crossed = 0

    def overlap(self, lo, hi):
        self.active = [g for g in self.active if g["end_mono_ns"] is None or g["end_mono_ns"] >= lo]
        while self.next is not None and self.next["start_mono_ns"] < hi:
            g = self.next
            self.next = next(self.records, None)
            self.crossed += 1
            if g["end_mono_ns"] is None or g["end_mono_ns"] >= lo:
                self.active.append(g)
        return self.active


def new_event(index, send, mono):
    return {
        "id": f"{index:06d}",
        "first_change_send_ns": send,
        "first_change_mono_ns": mono,
        "last_change_send_ns": send,
        "last_change_mono_ns": mono,
        "changes": [],
    }


def find_events(paths, db, spool, lo, hi, pre, post, group):
    gaps = GapSweep(ordered_gaps(db, only_target=True))
    event = None
    index = 0
    baseline = last_control = previous_send = previous_mono = None
    previous_epoch = 0
    previous_deltas = {}
    last_records = {}
    marker_count = 0
    observed = comparable = 0

    def finish(e):
        left = e["first_change_mono_ns"] - pre
        right = e["last_change_mono_ns"] + post + 1
        e.update(
            start_mono_ns=max(lo, left),
            end_mono_ns=min(hi, right),
            partial_before=left < lo,
            partial_after=right > hi,
        )
        write_line(spool, e)

    # The gap cursor is a SELECT on the same database. Stage new diagnostic notes
    # separately so its membership remains fixed throughout detection.
    db.execute("CREATE TABLE baseline_notes(lo INTEGER, detail TEXT)")
    for row, _ in raw_rows(paths, lo, hi):
        _, mono, topic, wire = row
        if TOPICS.get(topic) != "target":
            continue
        send, target = decoded(topic, wire)
        control = target[:, :-1]
        relevant = gaps.overlap(mono, mono + 1)
        invalid = any(
            mask_start(g) <= mono < (g["end_mono_ns"] if g["end_mono_ns"] is not None else INF)
            for g in relevant
        )
        # A measured gap starts just after the good left endpoint, even if its
        # journal timestamp is exactly that endpoint.
        epoch = gaps.crossed - sum(mask_start(g) > mono for g in relevant)
        interrupted = previous_send is not None and (epoch != previous_epoch or send <= previous_send)
        if invalid or interrupted:
            if event:
                finish(event)
                event = None
            last_records = {}
            previous_deltas = {}
        if invalid:
            continue
        if baseline is None or interrupted:
            if interrupted:
                marker = {
                    "kind": BASELINE,
                    "stream": "target",
                    "start_mono_ns": mono,
                    "end_mono_ns": mono,
                    "preceding_mono_ns": previous_mono,
                    "preceding_send_ns": previous_send,
                    "resumed_send_ns": send,
                    "value_changed": bool(np.any(np.abs(control - baseline) > DEADBAND)),
                }
                db.execute("INSERT INTO baseline_notes VALUES (?,?)", (mono, json.dumps(marker)))
                marker_count += 1
            baseline = control.copy()
            last_control = control
            previous_send, previous_mono, previous_epoch = send, mono, epoch
            continue

        comparable += 1
        delta = control - baseline
        axes = np.argwhere(np.abs(delta) > DEADBAND)
        if len(axes):
            if event and (
                mono - event["last_change_mono_ns"] > group
                or mono - event["first_change_mono_ns"] >= MAX_GROUP_NS
                or send - event["first_change_send_ns"] >= MAX_GROUP_NS
                or send - event["last_change_send_ns"] > group
            ):
                finish(event)
                event = None
            if event is None:
                index += 1
                event = new_event(index, send, mono)
                last_records = {}
            event.update(last_change_send_ns=send, last_change_mono_ns=mono)
        # A slow ramp may take several packets to leave the deadband. Keep its
        # direction across those increments, while an actual hold starts a new step.
        increment = control - last_control
        current_deltas = {key: sign for key, sign in previous_deltas.items() if sign * increment[key] > 0}
        for joint, column in axes:
            key = (joint, column)
            sign = int(np.sign(delta[key]))
            continuing = previous_deltas.get(key) == sign
            record = last_records.get(key)
            if not continuing or record is None:
                record = {
                    "joint": NAMES[joint],
                    "field": TARGET[column],
                    "before": float(baseline[key]),
                    "after": float(control[key]),
                    "send_ns": send,
                    "mono_ns": mono,
                    "onset": not continuing,
                    "previous_send_ns": previous_send,
                    "previous_mono_ns": previous_mono,
                    "updates": 0,
                }
                event["changes"].append(record)
                last_records[key] = record
            record.update(final_value=float(control[key]), last_send_ns=send, last_mono_ns=mono)
            record["updates"] += 1
            observed += 1
            baseline[key] = control[key]
            current_deltas[key] = sign
        previous_deltas = current_deltas
        last_control = control
        previous_send, previous_mono, previous_epoch = send, mono, epoch
    if event:
        finish(event)
    db.execute("INSERT INTO gaps SELECT lo,lo,'target',?,detail FROM baseline_notes", (BASELINE,))
    return index, observed, marker_count, comparable


def intervals(events):
    current = None
    for e in events:
        lo, hi = e["start_mono_ns"], e["end_mono_ns"]
        if current is not None and lo <= current[1]:
            current = (current[0], max(hi, current[1]))
        else:
            if current is not None:
                yield current
            current = (lo, hi)
    if current is not None:
        yield current


def raw_name(bucket):
    return f"raw/{bucket:012d}.jsonl.gz"


def copy_windows(out, paths, events, lo, hi, db):
    spans = intervals(events)
    span = next(spans, None)
    frames = Counter()
    db.execute("CREATE TABLE blocks(bucket INTEGER PRIMARY KEY)")
    if span is None:
        return frames
    with ExitStack() as sink:
        bucket = None
        for row, line in raw_rows(paths, lo, hi):
            _, mono, topic, _ = row
            while mono >= span[1]:
                span = next(spans, None)
                if span is None:
                    return frames
            if mono < span[0] or topic not in TOPICS:
                continue
            index = mono // BLOCK_NS
            if index != bucket:
                sink.close()
                block = sink.enter_context(gzip.open(out / raw_name(index), "xb", compresslevel=3))
                db.execute("INSERT INTO blocks VALUES (?)", (index,))
                bucket = index
            block.write(line)
            frames[topic] += 1
    return frames


def extract_events(session, data, out, *, pre_ms=1000, post_ms=1500, group_ms=100):
    """Extract once per prepared selection. The caller publishes the finished directory."""
    session, data, out = map(Path, (session, data, out))
    if not all(
        isinstance(v, (int, float)) and 0 <= v <= INF and math.isfinite(v)
        for v in (pre_ms, post_ms, group_ms)
    ):
        raise ValueError("Expected finite nonnegative command-window durations")
    if max(pre_ms, post_ms) > 60_000:
        raise ValueError("At most 60000 ms of pre/post context per margin")
    pre, post, group = (int(v * MILLION) for v in (pre_ms, post_ms, min(group_ms, MAX_GROUP_NS / MILLION)))
    prep = json.loads((data / "summary.json").read_text())
    if Path(prep["source"]).resolve() != session.resolve():
        raise ValueError("Prepared data refers to a different capture")
    paths = [session / "raw" / n for n in prep["raw_files"]]
    first, last = prep.get("first_closed_mono_ns"), prep.get("last_closed_mono_ns")
    lo = max(prep["start_ns"] or 0, first or 0)
    hi = min(prep["end_ns"] or INF, last + 1 if last is not None else lo)
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    with tempfile.TemporaryDirectory(dir=out) as tmp, closing(sqlite3.connect(Path(tmp) / "gaps.db")) as db:
        index_gaps(db, data / "gaps.jsonl")
        with tempfile.TemporaryFile("w+", dir=tmp) as spool:
            count, updates, baselines, comparable = find_events(paths, db, spool, lo, hi, pre, post, group)
            spool.seek(0)
            frames = copy_windows(out, paths, read_lines(spool), lo, hi, db)
            spool.seek(0)
            sweep = GapSweep(ordered_gaps(db))
            with (out / "events.jsonl").open("x") as catalog:
                for e in read_lines(spool):
                    a, b = e["start_mono_ns"], e["end_mono_ns"]
                    e["gaps"] = sweep.overlap(a, b)
                    buckets = db.execute(
                        "SELECT bucket FROM blocks WHERE bucket BETWEEN ? AND ? ORDER BY bucket",
                        (a // BLOCK_NS, (b - 1) // BLOCK_NS),
                    )
                    e["raw_blocks"] = [raw_name(i) for (i,) in buckets]
                    write_line(catalog, e)
        with (out / "gaps.jsonl").open("x") as journal:
            for gap in ordered_gaps(db):
                write_line(journal, gap)
    report = {
        "events": count,
        "comparable_target_pairs": comparable,
        "changed_field_updates": updates,
        "baselines_after_gap": baselines,
        "raw_frames": dict(frames),
        "pre_ms": pre_ms,
        "post_ms": post_ms,
        "group_ms": group_ms,
        "max_group_ms": MAX_GROUP_NS // MILLION,
        "field_absolute_deadband": DEADBAND,
        "joint_names": NAMES,
        "command_fields": list(TARGET[:-1]),
        "raw_files": prep["raw_files"],
        "unverified_tail": prep["unverified_tail"],
        "selection_clock": "host monotonic ns [start,end)",
        "onset_definition": "First above-deadband update following a hold or a reversal. Consecutive same-direction updates retain first and last times and values.",
        "source": str(session.resolve()),
    }
    (out / "extraction.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return report


@lru_cache(maxsize=12)
def _block(path, mtime_ns):
    # Adjacent windows share both their wire data on disk and recent bounded decode work.
    rows = {k: [] for k in SHAPES}
    with gzip.open(path, "rb") as src:
        for order, (wall, mono, topic, wire) in enumerate(read_lines(src)):
            key = TOPICS.get(topic)
            if key:
                send, val = decoded(topic, wire)
                rows[key].append((send, wall, mono, order, val))
    return rows


def load_window(out, event):
    """Return a decoded independent-clock window plus masks, epoch IDs and replay bounds."""
    left, right = event["start_mono_ns"], event["end_mono_ns"]
    selected = {k: [] for k in SHAPES}
    for name in event["raw_blocks"]:
        path = Path(out) / name
        for k, rows in _block(path, path.stat().st_mtime_ns).items():
            selected[k].extend(r for r in rows if left <= r[2] < right)
    data = {
        "joint_names": np.asarray(NAMES),
        "target_fields": np.asarray(TARGET),
        "state_fields": np.asarray(STATE),
        "imu_fields": np.asarray(["ax", "ay", "az", "wx", "wy", "wz", "qx", "qy", "qz", "qw"]),
        "cmd_fields": np.asarray(["vx", "vy", "yaw_rate"]),
    }
    for k, shape in SHAPES.items():
        rows = selected[k]
        val = np.array([r[4] for r in rows], dtype=np.float64).reshape(-1, *shape)
        clocks = np.array([r[:4] for r in rows], dtype=np.int64).reshape(-1, 4)
        send, _, mono, _ = clocks.T
        valid = np.ones(len(send), dtype=bool)
        epoch = np.zeros(len(send), dtype=np.int64)
        for g in event["gaps"]:
            if g["kind"] == BASELINE or g["stream"] not in (None, k):
                continue
            start = mask_start(g)
            end = g["end_mono_ns"]
            epoch += mono >= start
            if end is not None:
                epoch += mono >= end
            valid &= ~((mono >= start) & (mono < (INF if end is None else end)))
        if len(send):
            # Equal local timestamps still permit observation of a board reset in packet order.
            epoch += np.r_[0, np.cumsum(np.diff(send) <= 0)]
        data[k + "_valid"], data[k + "_epoch"], data[k] = valid, epoch, val
        alias = "" if k == "state" else "raw_" + k + "_"
        for i, label in enumerate(("send_ns", "rx_ns", "mono_ns", "order")):
            data[k + "_" + label] = data[alias + label] = clocks[:, i]
        if k != "state":
            data["raw_" + k] = val
    for i, f in enumerate(("q", "dq", "tau", *STATE[3:])):
        data[f] = data["state"][:, :, i]
        if f in ("state_num", "err_num", "heart"):
            data[f] = data[f].astype(np.int64)
    t0, t1, reason = model_bounds(data, event)
    data.update(t0_ns=np.int64(t0), t1_ns=np.int64(t1), dynamics_eligible=not reason, dynamics_reason=reason)
    return data


def model_bounds(a, event):
    required = ("state", "target", "imu")
    for k in required:
        if not len(a[k]):
            return 0, 0, "missing_" + k
    for g in event["gaps"]:
        if (
            g["kind"] != BASELINE
            and g["stream"] in (None, *required)
            and mask_start(g) < event["end_mono_ns"]
            and (g["end_mono_ns"] is None or g["end_mono_ns"] > event["start_mono_ns"])
        ):
            return 0, 0, g["kind"]
    send, mono = a["send_ns"], a["mono_ns"]
    supported = a["state_valid"].copy()
    for k in ("target", "imu"):
        t, m = a[k + "_send_ns"], a[k + "_mono_ns"]
        if np.any(np.diff(t) <= 0):
            return 0, 0, k + "_clock_reset"
        idx = np.searchsorted(t, send, side="right") - 1
        safe = np.maximum(idx, 0)
        received = (m[safe] < mono) | ((m[safe] == mono) & (a[k + "_order"][safe] <= a["state_order"]))
        supported &= (idx >= 0) & received & a[k + "_valid"][safe]
        supported &= send - t[safe] <= DEVICE_LIMIT_MS[k] * MILLION
        supported &= mono - m[safe] <= HOST_LIMIT_MS[k] * MILLION
    good = np.flatnonzero(supported)
    if len(good) < 2:
        return 0, 0, "insufficient_causal_initialization"
    t0, t1 = int(send[good[0]]), int(send[good[-1]])
    if t0 >= event["first_change_send_ns"] or t1 <= event["last_change_send_ns"]:
        return t0, t1, "change_outside_supported_interior"
    return t0, t1, ""
