"""Offline command-window contracts with encoded P30W packets on independent clocks."""

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from command_events import extract_events, load_window
from prepare import NAMES, STATE, TARGET, TOPICS, TYPES, prepare

MS = 1_000_000
HOST = 1_000_000_000
BOARD = 4_000_000_000


def packet(stream, ms, values=None, board_ms=None, mono_offset=0):
    topic = next(k for k, v in TOPICS.items() if v == stream)
    msg = TYPES[topic]()
    msg.schema_version = 1
    msg.send_time_ns = BOARD + (ms if board_ms is None else board_ms) * MS
    if stream in ("state", "target"):
        msg.joint_name = list(reversed(NAMES))
        msg.joint_num = 16
        for name in STATE if stream == "state" else TARGET:
            item = [0] * 16
            if name == "heart":
                item = [ms] * 16
            if name == "state_num":
                item = [4096] * 16
            for (joint, field), value in (values or {}).items():
                if name == field:
                    item[joint] = value
            setattr(msg, name, item[::-1])
    elif stream == "imu":
        msg.acceleration.x = ms if values is None else values
        msg.quaternion.w = 1
        for part in (msg.acceleration, msg.angular_velocity, msg.quaternion):
            part.schema_version = 1
            part.send_time_ns = msg.send_time_ns
    mono = HOST + ms * MS + mono_offset
    return [mono + 99_000, mono, topic, msg.encode().hex()]


class CommandWindows(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.session = Path(self.temp.name) / "source"
        (self.session / "raw").mkdir(parents=True)
        self.out = self.session.parent / "events"

    def run_extract(self, rows, *, logs=(), split=9, recover=False, **options):
        for n, part in enumerate((rows[:split], rows[split:]), 1):
            with gzip.open(self.session / "raw" / f"{n:06d}.jsonl.gz", "wb") as f:
                f.writelines(json.dumps(row).encode() + b"\n" for row in part)
        (self.session / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in logs))
        data = self.session.parent / "data"
        prepare(self.session, data, recover_closed=recover)

        self.summary = extract_events(self.session, data, self.out, **options)
        return [json.loads(line) for line in (self.out / "events.jsonl").read_text().splitlines()]

    def test_multifield_ramp_reversal_rollover_and_original_bytes(self):
        rows = []
        for k, value in enumerate([0, 0, 0.25, 0.5, 0.75, 0.5, 0.5, 0.75, 0.75, 0.75]):
            t = 2 * k
            fields = {(0, "position"): value, (6, "damping"): 2 if t >= 6 else 0}
            rows.extend(
                [
                    packet("imu", t),
                    packet("target", t, fields, mono_offset=1),
                    packet("state", t, mono_offset=2),
                ]
            )
            if k % 4 == 0:
                rows.append(packet("cmd", t, mono_offset=3))
        [event] = self.run_extract(rows, pre_ms=5, post_ms=6, group_ms=8)

        self.assertTrue(event["partial_before"] and event["partial_after"])
        changes = event["changes"]
        self.assertEqual(
            [(c["joint"], c["field"], c["send_ns"] - BOARD) for c in changes],
            [
                (NAMES[0], "position", 4 * MS),
                (NAMES[6], "damping", 6 * MS),
                (NAMES[0], "position", 10 * MS),
                (NAMES[0], "position", 14 * MS),
            ],
        )
        self.assertEqual(
            (changes[0]["before"], changes[0]["after"], changes[0]["final_value"], changes[0]["updates"]),
            (0, 0.25, 0.75, 3),
        )
        self.assertTrue(all(c["onset"] for c in changes))
        original = []
        for name in event["raw_blocks"]:
            with gzip.open(self.out / name, "rb") as f:
                original.extend(json.loads(line) for line in f)
        self.assertEqual(original, rows)
        a = load_window(self.out, event)
        self.assertTrue(a["dynamics_eligible"], a["dynamics_reason"])
        self.assertEqual((int(a["t0_ns"]), int(a["t1_ns"])), (BOARD, BOARD + 18 * MS))
        self.assertEqual(a["state"].shape, (10, 16, 8))
        np.testing.assert_array_equal(a["raw_target"][:, :, 0], a["target"][:, :, 0])
        self.assertEqual(a["raw_target"][5, 0, 0], 0.5)
        self.assertEqual(
            a["imu_fields"].tolist(), ["ax", "ay", "az", "wx", "wy", "wz", "qx", "qy", "qz", "qw"]
        )
        self.assertEqual(a["raw_cmd_send_ns"].tolist(), [BOARD, BOARD + 8 * MS, BOARD + 16 * MS])

    def test_only_heartbeat_and_sub_deadband_jitter(self):
        rows = [packet("target", i, {(0, "position"): (i % 2) * 1e-7}) for i in range(12)]
        self.assertEqual(self.run_extract(rows), [])
        self.assertEqual(self.summary.get("comparable_target_pairs"), 11)
        self.assertEqual(list((self.out / "raw").glob("*.gz")), [])
        self.assertIn("stream_missing", (self.out / "gaps.jsonl").read_text())

    def test_no_false_change_at_reconnect_queue_loss_or_board_reset(self):
        rows = []
        for t, val, board in [
            (0, 0, 0),
            (2, 1, 2),
            (4, 2, 4),
            (6, 4, 6),
            (8, 5, 8),
            (10, 10, 1),
            (12, 12, 3),
            (50, 15, 41),
            (52, 16, 43),
        ]:
            rows.extend(
                [
                    packet("target", t, {(1, "effort"): val}, board_ms=board),
                    packet("state", t, board_ms=board, mono_offset=1),
                ]
            )
        logs = [
            {"event": "ssh_down", "host_mono_ns": HOST + 3 * MS},
            {"event": "ssh_up", "host_mono_ns": HOST + 4 * MS},
            {
                "event": "queue_loss",
                "topic": "latentos/joint_command_mit",
                "host_mono_ns": HOST + 6 * MS,
                "first_mono_ns": HOST + 5 * MS,
                "last_mono_ns": HOST + 5 * MS,
            },
        ]
        events = self.run_extract(rows, logs=logs, pre_ms=100, post_ms=100, group_ms=10)
        changes = [c for e in events for c in e["changes"]]
        self.assertEqual([c["after"] for c in changes], [1, 5, 12, 16])
        self.assertEqual(len(events), 4)

        window = load_window(self.out, events[0])
        self.assertFalse(window["dynamics_eligible"])
        self.assertGreater(len(np.unique(window["target_epoch"])), 3)
        markers = [json.loads(x)["kind"] for x in (self.out / "gaps.jsonl").read_text().splitlines()]
        self.assertTrue(
            {
                "ssh_outage",
                "queue_loss",
                "device_clock_nonincreasing",
                "device_publish_gap",
                "host_receive_gap",
                "mit_baseline_after_gap",
            }
            <= set(markers)
        )
        files = list((self.out / "raw").glob("*.gz"))
        self.assertEqual(sum(len(gzip.decompress(f.read_bytes()).splitlines()) for f in files), len(rows))

    def test_frozen_imu_marks_start_until_first_changed_sample(self):
        rows = []
        for t in range(0, 113, 2):
            rows.extend(
                [
                    packet("imu", t, 7 if t < 110 else 8 + t),
                    packet("target", t, {(0, "effort"): int(t >= 100)}, mono_offset=1),
                    packet("state", t, mono_offset=2),
                ]
            )
        [event] = self.run_extract(rows, pre_ms=150, post_ms=50)

        window = load_window(self.out, event)
        self.assertFalse(window["dynamics_eligible"])
        self.assertFalse(window["imu_valid"][:55].any())
        self.assertTrue(window["imu_valid"][55:].all())

    def test_future_host_arrival_cannot_seed_model_start(self):
        rows = [
            packet("target", 0),
            packet("state", 0, mono_offset=1),
            packet("imu", 0, mono_offset=2),
            packet("target", 2, {(0, "position"): 1}),
            packet("state", 2, mono_offset=1),
            packet("imu", 2, mono_offset=2),
            packet("imu", 4),
            packet("target", 4, {(0, "position"): 1}, mono_offset=1),
            packet("state", 4, mono_offset=2),
            packet("state", 6),
            packet("target", 6, {(0, "position"): 1}, mono_offset=1),
            packet("imu", 8),
            packet("target", 8, {(0, "position"): 1}, mono_offset=1),
            packet("state", 8, mono_offset=2),
        ]
        [event] = self.run_extract(rows, pre_ms=10, post_ms=10)

        window = load_window(self.out, event)
        self.assertEqual(int(window["t0_ns"]), BOARD + 4 * MS)

    def test_incomplete_closed_prefix_and_unrelated_historical_topics(self):
        # The verified capture ends at 4 ms; source interruption is open, the tail is unverified.
        rows = [
            packet("target", 0),
            packet("state", 0),
            packet("target", 2, {(3, "velocity"): 1}),
            [HOST + 2 * MS, HOST + 2 * MS, "other/raw", "ffaa"],
            packet("state", 2),
            packet("target", 4, {(3, "velocity"): 1}),
        ]
        logs = [{"event": "capture_start", "host_mono_ns": HOST}]
        [event] = self.run_extract(rows, logs=logs, recover=True, pre_ms=10, post_ms=20)
        self.assertTrue(self.summary["unverified_tail"] and event["partial_after"])
        interrupted = [g for g in event["gaps"] if g["kind"] == "recording_interrupted"]
        self.assertEqual(len(interrupted), 1)
        self.assertIsNone(interrupted[0]["end_mono_ns"])
        self.assertNotIn("other/raw", self.summary["raw_frames"])
        saved = []
        for block in event["raw_blocks"]:
            with gzip.open(self.out / block, "rt") as f:
                saved.extend(json.loads(line) for line in f)
        self.assertEqual(saved, [r for r in rows if r[2] != "other/raw"])

    def test_slow_monotone_sub_deadband_steps_form_one_observed_ramp(self):
        rows = [packet("target", t, {(0, "effort"): 0.4e-6 * t}) for t in range(14)]
        [event] = self.run_extract(rows, pre_ms=2, post_ms=2, group_ms=100)
        self.assertEqual(len(event["changes"]), 1)
        self.assertEqual(event["changes"][0]["send_ns"], BOARD + 3 * MS)
        self.assertEqual(event["changes"][0]["last_send_ns"], BOARD + 12 * MS)
        self.assertEqual(event["changes"][0]["updates"], 4)

    def test_dense_changes_tile_without_fake_restart_and_overlap_is_byte_deduplicated(self):

        rows = [packet("target", t, {(0, "effort"): float(t)}) for t in range(31)]
        # Keep the normal cadence; shorten the internal tiling duration for this clock fixture.
        with patch("command_events.MAX_GROUP_NS", 10 * MS), patch("command_events.BLOCK_NS", 4 * MS):
            events = self.run_extract(rows, pre_ms=2, post_ms=3, group_ms=5)

            self.assertEqual([e["first_change_send_ns"] - BOARD for e in events], [MS, 11 * MS, 21 * MS])
            self.assertEqual([e["changes"][0]["onset"] for e in events], [True, False, False])
            a = load_window(self.out, events[1])
            np.testing.assert_array_equal(a["target_send_ns"] - BOARD, np.arange(9, 24) * MS)
            all_rows = []
            for path in sorted((self.out / "raw").glob("*.gz")):
                with gzip.open(path, "rb") as file:
                    all_rows.extend(map(json.loads, file))
            self.assertEqual(all_rows, rows)

    def test_only_target_publication_cannot_establish_unchanged_commands(self):
        self.assertEqual(self.run_extract([packet("target", 0)]), [])
        self.assertEqual(self.summary.get("comparable_target_pairs"), 0)

    def test_recovery_tail_beyond_final_record_does_not_invalidate_observed_motion(self):
        rows = []
        for t in range(0, 11, 2):
            rows.extend(
                [
                    packet("imu", t),
                    packet("target", t, {(0, "effort"): int(t >= 6)}, mono_offset=1),
                    packet("state", t, mono_offset=2),
                ]
            )
        [event] = self.run_extract(
            rows, logs=[{"event": "capture_start", "host_mono_ns": HOST}], recover=True, pre_ms=20, post_ms=20
        )

        w = load_window(self.out, event)
        self.assertTrue(event["partial_after"])
        self.assertTrue(w["dynamics_eligible"], w["dynamics_reason"])
        self.assertEqual(w["t1_ns"], BOARD + 10 * MS)
