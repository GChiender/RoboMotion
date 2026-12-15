#!/usr/bin/env python3
"""Prepare synchronized P30W motion observations from closed raw shards, offline."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import gzip
import io
import json
import os
from pathlib import Path
import re
import runpy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Use the recorded P30W schema and canonical joint order already used by the data store.
shared = runpy.run_path(str(ROOT / "实验/P30W_复测_20261210T064009Z/对齐/export.py"))
TOPICS, NAMES, STATE, TARGET = (shared[k] for k in ("TOPICS", "NAMES", "STATE", "TARGET"))
values, unpack, align = (shared[k] for k in ("values", "unpack", "align"))
sys.path.insert(
    0, str(os.environ.get("P30_SDK") or Path.home() / ".cache/p30-walk-capture/x86-debebd3dafed3d10aaba2ba9")
)
try:
    import latentos.codec as codec
finally:
    sys.path.pop(0)
TYPES = {
    "latentos/imu": codec.ImuData,
    "latentos/joint_state": codec.JointStateData,
    "latentos/joint_command_mit": codec.JointCommandMitData,
    "latentos/mc/se2_velocity_command": codec.Se2VelocityCommandData,
}
DEVICE_LIMIT_MS = {"imu": 10, "state": 4, "target": 4, "cmd": 100}
HOST_LIMIT_MS = {"imu": 20, "state": 20, "target": 20, "cmd": 100}
MILLION = 1_000_000


def plain(packet):
    if hasattr(packet, "__slots__"):
        return {k: plain(getattr(packet, k)) for k in packet.__slots__}
    if isinstance(packet, (list, tuple)):
        return [plain(x) for x in packet]
    return packet


def packets(paths, start, end, source_bounds, source_counts):
    previous = None
    for path in paths:
        with gzip.open(path, "rt") as source:
            for row in source:
                wall, mono, topic, payload = json.loads(row)
                if type(mono) is not int or mono <= 0 or type(wall) is not int or wall <= 0:
                    raise ValueError("Invalid host timestamp")
                if previous is not None and mono < previous:
                    raise ValueError(
                        "Host monotonic clock regressed within session; recording order is ambiguous"
                    )
                previous = mono
                source_bounds.setdefault("first_closed_mono_ns", mono)
                source_bounds["last_closed_mono_ns"] = mono
                if topic in TYPES:
                    source_counts[topic] += 1
                if (
                    topic not in TYPES
                    or (start is not None and mono < start)
                    or (end is not None and mono >= end)
                ):
                    continue
                buf = io.BytesIO(bytes.fromhex(payload))
                msg = TYPES[topic].decode(buf)
                if buf.read(1) or msg.schema_version != msg.SCHEMA_VERSION or msg.send_time_ns <= 0:
                    raise ValueError(f"Unsupported or damaged {topic} payload")
                if topic == "latentos/imu" and any(
                    part.send_time_ns != msg.send_time_ns
                    for part in (msg.angular_velocity, msg.acceleration, msg.quaternion)
                ):
                    raise ValueError("IMU components do not share the envelope timestamp")
                yield TOPICS[topic], (msg.send_time_ns, wall, mono, values(TOPICS[topic], plain(msg)))


def session_events(session, recover_closed):
    entries = []
    for name in ("events.jsonl", "tunnel.jsonl"):
        p = session / name
        if p.is_file():
            with p.open() as file:
                for line in file:
                    if line.strip():
                        try:
                            entries.append(json.loads(line))
                        except json.JSONDecodeError:
                            if not (recover_closed and not line.endswith("\n")):
                                raise
    return sorted(entries, key=lambda e: e["host_mono_ns"])


def intervals(events):
    """Produce half-open host-clock intervals. Open right endpoints indicate unrecovered loss."""
    opened = {}
    out = []

    def issue(kind, topic, left, right):
        out.append(dict(kind=kind, topic=topic, start_mono_ns=left, end_mono_ns=right))

    for e in events:
        event, ts = e["event"], e["host_mono_ns"]
        topic = e.get("topic")
        if event == "queue_loss":
            issue("queue_loss", topic, e["first_mono_ns"], e["last_mono_ns"] + 1)
        elif event in ("topic_silent", "topic_resumed"):
            key = ("topic_silent", topic)
            if event == "topic_silent":
                opened.setdefault(key, e.get("gap_start_mono_ns", ts) + 1)
            else:
                issue(*key, opened.pop(key, e.get("gap_start_mono_ns", ts) + 1), e.get("gap_end_mono_ns", ts))
        elif event in ("transport_down", "transport_up", "ssh_down", "ssh_up"):
            key = ("ssh_outage" if event.startswith("ssh_") else "transport_outage", None)
            if event.endswith("_down"):
                opened.setdefault(key, ts)
            elif key in opened:
                issue(*key, opened.pop(key), ts)
    for key, left in opened.items():
        issue(*key, left, None)
    return out


class Prepared:
    def __init__(self, out, chunk_frames, journal_only=False):
        self.out = out
        self.journal_only = journal_only
        self.limit = chunk_frames
        self.count = Counter()
        self.valid = Counter()
        self.gap_counts = Counter()
        self.blackouts = {k: np.empty(0, dtype=np.int64) for k in TOPICS.values()}
        self.files = 0
        self.unanchored = 0
        self.run_id = 0
        self.new_run()

    def configure_blackouts(self, spans):
        # Merge intervals per stream. An odd number of crossed boundaries means the
        # timestamp is in a confirmed loss interval; a differing count means an
        # intervening loss separates the source frame from its joint anchor.
        for topic, key in TOPICS.items():
            ranges = sorted(
                (lo, hi if hi is not None else np.iinfo(np.int64).max)
                for lo, hi, affected in spans
                if affected in (None, topic)
            )
            edges = []
            for lo, hi in ranges:
                if edges and lo <= edges[-1]:
                    edges[-1] = max(edges[-1], hi)
                else:
                    edges.extend((lo, hi))
            self.blackouts[key] = np.asarray(edges, dtype=np.int64)

    def new_run(self):
        self.run_id += 1
        self.started = False
        self.rows = {key: [] for key in DEVICE_LIMIT_MS}
        self.context = Counter()
        self.pending = 0
        self.freeze_start = None
        self.freeze_start_mono = None
        self.old_imu = None
        self.flat = False

    def gap(self, kind, **fields):
        self.gap_counts[kind] += 1
        self.journal.write(json.dumps(dict(kind=kind, **fields), allow_nan=False) + "\n")

    def cut(self):
        self.flush(final=True)
        self.new_run()

    def add(self, key, packet, num):
        send, wall, mono, val = packet
        stale = False
        if key == "imu":
            if self.old_imu is None or self.old_imu != val[:6]:
                if self.flat:
                    self.gap(
                        "unchanged_imu_values_end",
                        start_send_ns=self.freeze_start,
                        end_send_ns=send,
                        start_mono_ns=self.freeze_start_mono,
                        end_mono_ns=mono,
                        topic="latentos/imu",
                    )
                self.freeze_start = send
                self.freeze_start_mono = mono
                self.flat = False
            elif send - self.freeze_start >= 100 * MILLION:
                if not self.flat:
                    self.gap(
                        "unchanged_imu_values_candidate",
                        start_send_ns=self.freeze_start,
                        start_mono_ns=self.freeze_start_mono,
                        detected_send_ns=send,
                        detected_mono_ns=mono,
                        topic="latentos/imu",
                    )
                self.flat = True
            self.old_imu = val[:6]
            stale = self.flat
        self.rows[key].append((send, wall, mono, num, val, stale))
        self.count[key] += 1
        self.pending += 1
        if len(self.rows["state"]) >= self.limit or self.pending >= self.limit * 4:
            self.flush(final=False)

    def flush(self, final):
        if not self.pending:
            return
        self.pending = 0
        stamps, state = unpack(self.rows["state"], "state")
        out = dict(
            joint_names=np.array(NAMES),
            target_fields=np.array(TARGET),
            imu_fields=np.array("ax ay az wx wy wz qx qy qz qw".split()),
            cmd_fields=np.array(["vx", "vy", "yaw_rate"]),
            send_ns=stamps[:, 0],
            rx_ns=stamps[:, 1],
            mono_ns=stamps[:, 2],
            run_id=np.int64(self.run_id),
        )
        sequence = np.zeros(len(stamps), dtype=bool)
        if len(sequence):
            sequence[0] = not self.started
            self.started = True
        out["sequence_start"] = sequence
        for i, name in enumerate(("q", "dq", "tau", *STATE[3:])):
            data = state[:, :, i]
            if name in ("state_num", "err_num", "heart"):
                data = data.astype(np.int64)
            out[name] = data
        last_mono = max(rows[-1][2] for rows in self.rows.values() if rows)
        state_region = np.searchsorted(self.blackouts["state"], stamps[:, 2], side="right")
        out["joint_observation_valid"] = (state_region % 2) == 0
        self.rows["state"] = []
        for key in ("imu", "target", "cmd"):
            rows = self.rows[key]
            times, raw = unpack(rows, key)
            out["raw_" + key] = raw
            out["raw_" + key + "_context_count"] = np.int64(self.context[key])
            for j, field in enumerate(("send", "rx", "mono")):
                out["raw_" + key + "_" + field + "_ns"] = times[:, j]
            limit = DEVICE_LIMIT_MS[key] * MILLION
            idx, age, valid = align(stamps, times, limit)
            ready = np.flatnonzero(idx >= 0)
            valid[ready] &= (stamps[ready, 2] - times[idx[ready], 2]) <= HOST_LIMIT_MS[key] * MILLION
            edges = self.blackouts[key]
            if edges.size:
                anchor_region = np.searchsorted(edges, stamps[ready, 2], side="right")
                source_region = np.searchsorted(edges, times[idx[ready], 2], side="right")
                valid[ready] &= ((anchor_region % 2) == 0) & (anchor_region == source_region)
            valid &= out["joint_observation_valid"]
            if key == "imu":
                flat = np.array([r[5] for r in rows], dtype=bool)
                out["raw_imu_unchanged_100ms"] = flat
                valid[ready] &= ~flat[idx[ready]]
            out[key + "_index"], out[key + "_age_ns"], out[key + "_valid"] = idx, age, valid
            out[key + "_max_age_ns"] = np.int64(limit)
            out[key] = np.full((len(stamps), *raw.shape[1:]), np.nan)
            out[key][valid] = raw[idx[valid]]
            self.valid[key] += int(valid.sum())
            if not final:
                # Retain only recent in-order candidates for the next storage chunk;
                # rows are flagged as context so independent source counts stay exact.
                begin = np.searchsorted(times[:, 2], last_mono - HOST_LIMIT_MS[key] * MILLION)
                self.rows[key] = rows[begin:]
                self.context[key] = len(self.rows[key])
        out["motion_valid"] = out["target_valid"] & out["imu_valid"]
        out["all_valid"] = out["motion_valid"] & out["cmd_valid"]
        self.valid["motion"] += int(out["motion_valid"].sum())
        if self.journal_only:
            return
        if len(stamps):
            self.files += 1
            where = self.out / "segments" / f"{self.files:06d}.npz"
            out["chunk_index"] = np.int64(self.files)
        else:
            self.unanchored += 1
            folder = self.out / "unanchored"
            folder.mkdir(exist_ok=True)
            where = folder / f"{self.unanchored:06d}.npz"
            out["chunk_index"] = np.int64(self.unanchored)
        with where.with_suffix(".partial").open("xb") as sink:
            np.savez_compressed(sink, **out)
        where.with_suffix(".partial").rename(where)


def prepare(
    session,
    output,
    start_ns=None,
    end_ns=None,
    chunk_frames=10000,
    recover_closed=False,
    *,
    journal_only=False,
):
    session = Path(session)
    with ExitStack() as stack:
        for name in ("record.lock", "capture-writer.lock"):
            path = session / name
            if path.exists():
                owner = stack.enter_context(path.open("rb"))
                try:
                    fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError("The acquisition process is active") from error
        return _prepare(session, output, start_ns, end_ns, chunk_frames, recover_closed, journal_only)


def _prepare(session, output, start_ns, end_ns, chunk_frames, recover_closed, journal_only):
    session, output = Path(session), Path(output)
    if chunk_frames < 1 or (start_ns is not None and end_ns is not None and start_ns >= end_ns):
        raise ValueError("Expected positive chunk size and nonempty half-open time window")
    raw = session / "raw"
    closed = sorted(p for p in raw.glob("*.jsonl.gz") if re.fullmatch(r"\d{6}\.jsonl\.gz", p.name))
    partial = list(raw.glob("*.partial*"))
    paths = []
    partial_ids = {p.name[:6] for p in partial}
    for n, p in enumerate(closed, 1):
        if p.name[:6] != f"{n:06d}" or p.name[:6] in partial_ids:
            break
        paths.append(p)
    ignored = sorted(p.name for p in [*closed[len(paths) :], *partial])
    ev = session_events(session, recover_closed)
    status_path = session / "capture.json"
    capture = json.loads(status_path.read_text()) if status_path.is_file() else {}
    status = capture.get("state")
    closed_expected = capture.get("closed_segments")
    started = any(e["event"] == "capture_start" for e in ev)
    finished = next((e for e in reversed(ev) if e["event"] == "capture_stop"), {})
    incomplete = bool(
        ignored
        or (started and not finished)
        or (closed_expected is not None and closed_expected != len(paths))
        or status in ("recording", "failed")
        or finished.get("state") == "failed"
    )
    if incomplete and not recover_closed:
        raise ValueError("Acquisition did not close cleanly: use --recover-closed after acquisition exits")
    if not paths:
        raise ValueError("No contiguous closed raw prefix starting at 000001")
    source_bounds = {}
    source_counts = Counter()
    output.mkdir(parents=True, exist_ok=False)
    (output / "segments").mkdir()
    records = Prepared(output, chunk_frames, journal_only)
    first = {}
    last = {}
    windows = intervals(ev)
    session_start = next((e["host_mono_ns"] for e in ev if e["event"] == "capture_start"), None)
    session_end = next((e["host_mono_ns"] for e in reversed(ev) if e["event"] == "capture_stop"), None)
    low = start_ns if start_ns is not None else session_start
    high = end_ns if end_ns is not None else session_end
    global_cut = set()
    inhibit = []
    with (output / "gaps.jsonl").open("x") as records.journal:
        for gap in windows:
            lo, hi = gap["start_mono_ns"], gap["end_mono_ns"]
            if (
                (hi is not None and hi <= lo)
                or (high is not None and lo >= high)
                or (low is not None and hi is not None and hi <= low)
            ):
                continue
            left = max(lo, low) if low is not None else lo
            right = high if hi is None else (min(hi, high) if high is not None else hi)
            records.gap(**dict(gap, start_mono_ns=left, end_mono_ns=right))
            # SE2 is optional; its own age filter also rejects prior stale intent.
            inhibit.append((left, right, gap["topic"]))
            if gap["topic"] == "latentos/mc/se2_velocity_command":
                continue
            global_cut.add(left)
            if right is not None:
                global_cut.add(right)
        records.configure_blackouts(inhibit)
        cuts = iter(sorted(global_cut))
        boundary = next(cuts, None)
        for n, (key, packet) in enumerate(packets(paths, start_ns, end_ns, source_bounds, source_counts)):
            send, _, mono, _ = packet
            if boundary is not None and mono >= boundary:
                records.cut()
                while boundary is not None and mono >= boundary:
                    boundary = next(cuts, None)
            first.setdefault(key, mono)
            previous = last.get(key)
            if previous:
                old_send, old_mono, previous_run = previous
                reasons = []
                if send <= old_send:
                    reasons.append("device_clock_nonincreasing")
                elif send - old_send > DEVICE_LIMIT_MS[key] * MILLION:
                    reasons.append("device_publish_gap")
                if mono - old_mono > HOST_LIMIT_MS[key] * MILLION:
                    reasons.append("host_receive_gap")
                if reasons:
                    for reason in reasons:
                        records.gap(
                            reason,
                            stream=key,
                            start_send_ns=old_send,
                            end_send_ns=send,
                            start_mono_ns=old_mono,
                            end_mono_ns=mono,
                        )
                    if (
                        key != "cmd" and previous_run == records.run_id
                    ) or "device_clock_nonincreasing" in reasons:
                        records.cut()
            last[key] = (send, mono, records.run_id)
            records.add(key, packet, n)
        records.flush(final=True)
        if (
            not incomplete
            and "frames" in capture
            and any(source_counts[k] != capture["frames"].get(k, 0) for k in TYPES)
        ):
            raise ValueError("Raw frame counts disagree with capture.json; verify the source")
        if incomplete:
            cutoff = source_bounds.get("last_closed_mono_ns")
            records.gap(
                "recording_interrupted",
                start_mono_ns=cutoff,
                end_mono_ns=None,
                unverified_tail=True,
                overlaps_requested_window=end_ns is None or cutoff is None or end_ns > cutoff,
                ignored_raw_files=ignored,
            )
        lo = low if low is not None else source_bounds.get("first_closed_mono_ns")
        last_closed = source_bounds.get("last_closed_mono_ns")
        hi = high if high is not None else (last_closed + 1 if last_closed is not None else None)
        if lo is not None and hi is not None and hi < lo:
            if start_ns is None:
                lo = hi
            else:
                hi = lo
        for key in TOPICS.values():
            if key not in first:
                records.gap("stream_missing", stream=key, start_mono_ns=lo, end_mono_ns=hi)
                continue
            if first[key] - lo > HOST_LIMIT_MS[key] * MILLION:
                records.gap("stream_missing_head", stream=key, start_mono_ns=lo, end_mono_ns=first[key])
            if hi - last[key][1] > HOST_LIMIT_MS[key] * MILLION:
                records.gap("stream_missing_tail", stream=key, start_mono_ns=last[key][1], end_mono_ns=hi)
    summary = dict(
        source=str(session.resolve()),
        recover_closed=recover_closed,
        unverified_tail=incomplete,
        ignored_raw_files=ignored,
        expected_closed_segments=closed_expected,
        **source_bounds,
        raw_files=[p.name for p in paths],
        start_ns=start_ns,
        end_ns=end_ns,
        selection_clock="host_mono_ns; inclusive start, exclusive end",
        topic_frames={k: records.count[v] for k, v in TOPICS.items()},
        valid_joint_frames=dict(records.valid),
        motion_frames=int(records.valid["motion"]),
        joint_frames=int(records.count["state"]),
        coverage=(
            "no_joint_feedback"
            if not records.count["state"]
            else "joint_feedback_only"
            if not records.valid["motion"]
            else "aligned_motion_available"
        ),
        segments=records.files,
        unanchored_chunks=records.unanchored,
        gaps=dict(records.gap_counts),
        device_gap_ms=DEVICE_LIMIT_MS,
        host_gap_ms=HOST_LIMIT_MS,
        units=dict(q="rad", dq="rad/s", tau="feedback effort", accel="m/s^2", gyro="rad/s", quat="xyzw"),
    )
    with (output / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--start-ns", type=int, help="inclusive host monotonic ns")
    p.add_argument("--end-ns", type=int, help="exclusive host monotonic ns")
    p.add_argument(
        "--recover-closed",
        action="store_true",
        help="read only the contiguous closed prefix after recorder exit",
    )
    a = p.parse_args()
    try:
        r = prepare(a.session, a.output, a.start_ns, a.end_ns, recover_closed=a.recover_closed)
    except (OSError, ValueError, EOFError) as ex:
        p.exit(2, f"Preparation failed: {ex}\n")
    print(f"{r['joint_frames']} joint frames; {r['motion_frames']} aligned IMU + MIT target. {a.output}")


if __name__ == "__main__":
    main()
