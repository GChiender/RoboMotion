"""Offline alignment contract, using the installed device codec and synthetic packets."""

import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from prepare import prepare, NAMES, STATE, TARGET, TOPICS, TYPES

MS = 1_000_000
CLOCK = 1000 * MS


def frame(short, board, received, sample=1):
    topic = next(k for k, v in TOPICS.items() if v == short)
    msg = TYPES[topic]()
    msg.schema_version = 1
    msg.send_time_ns = board
    if short in ("state", "target"):
        msg.joint_name = list(reversed(NAMES))
        msg.joint_num = 16
        for f in STATE if short == "state" else TARGET:
            setattr(msg, f, list(reversed(range(16))))
    elif short == "imu":
        msg.acceleration.x = sample
        msg.quaternion.w = 1.0
        for item in (msg.acceleration, msg.angular_velocity, msg.quaternion):
            item.schema_version = 1
            item.send_time_ns = board
    return [10 * CLOCK + received, received, topic, msg.encode().hex()]


class Alignment(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.session = Path(self.tmp.name) / "capture"
        (self.session / "raw").mkdir(parents=True)
        self.out = Path(self.tmp.name) / "output"

    def segment(self, index, rows):
        p = self.session / "raw" / f"{index:06d}.jsonl.gz"
        with gzip.open(p, "wt") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def load(self):
        return [dict(np.load(f, allow_pickle=False)) for f in sorted((self.out / "segments").glob("*.npz"))]

    def test_crop_causality_fields_normal_rollover(self):
        self.segment(
            1,
            [
                frame("target", CLOCK, CLOCK),
                frame("imu", CLOCK, CLOCK + 1),
                frame("state", CLOCK + 2, CLOCK + 2),
            ],
        )
        self.segment(
            2,
            [
                frame("imu", CLOCK + 4 * MS, CLOCK + 2 * MS, 2),
                frame("state", CLOCK + 2 * MS, CLOCK + 2 * MS + 1),
                frame("state", CLOCK + 4 * MS, CLOCK + 4 * MS),
            ],
        )
        prepare(self.session, self.out, start_ns=CLOCK + 1, end_ns=CLOCK + 4 * MS)
        [a] = self.load()
        self.assertEqual(a["q"].shape, (2, 16))
        np.testing.assert_array_equal(a["q"][0], range(16))
        self.assertEqual(a["imu"][:, 0].tolist(), [1.0, 1.0])
        self.assertFalse(a["target_valid"].any())
        self.assertTrue(np.isnan(a["target"]).all())
        self.assertFalse(a["cmd_valid"].any())
        self.assertEqual(a["sequence_start"].tolist(), [True, False])
        self.assertTrue((self.out / "gaps.jsonl").is_file())

    def test_source_clock_jump_and_ssh_outage(self):
        rows = [
            frame("imu", CLOCK, CLOCK),
            frame("target", CLOCK, CLOCK + 1),
            frame("state", CLOCK, CLOCK + 2),
            frame("state", CLOCK + 1, CLOCK + MS * 2),
            frame("imu", CLOCK + 1, CLOCK + MS * 2 + 1),
            frame("state", 100, CLOCK + MS * 3),
        ]
        self.segment(1, rows)
        (self.session / "tunnel.jsonl").write_text(
            "\n".join(
                json.dumps({"event": kind, "host_mono_ns": t})
                for kind, t in [("ssh_down", CLOCK + 3), ("ssh_up", CLOCK + MS)]
            )
            + "\n"
        )
        prepare(self.session, self.out)
        blocks = self.load()
        self.assertGreaterEqual(len(set(int(b["run_id"]) for b in blocks)), 3)
        self.assertEqual([x for b in blocks for x in b["imu_valid"]], [True, False, False])
        self.assertEqual([x for b in blocks for x in b["target_valid"]], [True, False, False])
        kinds = {json.loads(l)["kind"] for l in (self.out / "gaps.jsonl").read_text().splitlines()}
        self.assertTrue({"ssh_outage", "device_clock_nonincreasing"} <= kinds)

    def test_command_drop_does_not_bridge_and_temp_index_is_local(self):
        self.segment(
            1,
            [
                frame("imu", CLOCK, CLOCK),
                frame("target", CLOCK, CLOCK + 1),
                frame("state", CLOCK, CLOCK + 2),
                frame("state", CLOCK + 2 * MS, CLOCK + 2 * MS),
                frame("state", CLOCK + 4 * MS, CLOCK + 4 * MS),
            ],
        )
        (self.session / "events.jsonl").write_text(
            json.dumps(
                {
                    "event": "queue_loss",
                    "host_mono_ns": CLOCK + 3 * MS,
                    "topic": "latentos/joint_command_mit",
                    "first_mono_ns": CLOCK + MS,
                    "last_mono_ns": CLOCK + 2 * MS,
                }
            )
            + "\n"
        )
        prepare(self.session, self.out, chunk_frames=1)
        blocks = self.load()
        self.assertEqual([x for b in blocks for x in b["target_valid"]], [True, False, False])
        self.assertEqual(
            sum(int(b["sequence_start"].sum()) for b in blocks), len(set(int(b["run_id"]) for b in blocks))
        )

    def test_context_across_processing_chunk(self):
        self.segment(
            1,
            [
                frame("imu", CLOCK, CLOCK),
                frame("target", CLOCK, CLOCK + 1),
                frame("state", CLOCK, CLOCK + 2),
                frame("state", CLOCK + 2 * MS, CLOCK + 2 * MS),
            ],
        )
        prepare(self.session, self.out, chunk_frames=1)
        a, b = self.load()
        self.assertEqual(a["run_id"], b["run_id"])
        self.assertFalse(b["sequence_start"][0])
        self.assertTrue(b["motion_valid"][0])
        self.assertEqual(int(b["raw_imu_context_count"]), 1)
        np.testing.assert_array_equal(b["raw_imu"][b["imu_index"]], b["imu"])

    def test_confirmed_outage_masks_buffered_arrivals(self):
        self.segment(
            1,
            [
                frame("state", CLOCK, CLOCK),
                frame("imu", CLOCK + MS, CLOCK + MS + 1),
                frame("target", CLOCK + MS, CLOCK + MS + 2),
                frame("state", CLOCK + MS, CLOCK + MS + 3),
            ],
        )
        (self.session / "tunnel.jsonl").write_text(
            json.dumps({"event": "ssh_down", "host_mono_ns": CLOCK + 1}) + "\n"
        )
        prepare(self.session, self.out)
        blocks = self.load()
        self.assertFalse(any(b["motion_valid"].any() for b in blocks))
        self.assertEqual(sum(len(b["q"]) for b in blocks), 2)

    def test_optional_se2_gap_preserves_required_alignment(self):
        self.segment(
            1,
            [
                frame("cmd", CLOCK, CLOCK),
                frame("imu", CLOCK, CLOCK + 1),
                frame("target", CLOCK, CLOCK + 2),
                frame("state", CLOCK, CLOCK + 3),
                frame("state", CLOCK + 2 * MS, CLOCK + 2 * MS),
            ],
        )
        (self.session / "events.jsonl").write_text(
            json.dumps(
                {
                    "event": "topic_silent",
                    "topic": "latentos/mc/se2_velocity_command",
                    "host_mono_ns": CLOCK + 2 * MS,
                    "gap_start_mono_ns": CLOCK,
                }
            )
            + "\n"
        )
        prepare(self.session, self.out)
        [a] = self.load()
        self.assertTrue(a["motion_valid"].all())
        self.assertFalse(a["cmd_valid"][-1])

    def test_recovery_closed_prefix_and_unknown_end(self):
        self.segment(1, [frame("imu", CLOCK, CLOCK), frame("state", CLOCK, CLOCK + 1)])
        self.segment(3, [frame("state", CLOCK + MS, CLOCK + MS)])
        dangling = self.session / "raw" / "000002.jsonl.gz.partial"
        dangling.write_bytes(b"truncated raw")
        (self.session / "events.jsonl").write_bytes(
            (json.dumps({"event": "capture_start", "host_mono_ns": CLOCK - 1}) + '\n{"broken":').encode()
        )
        with self.assertRaises(ValueError):
            prepare(self.session, self.out)
        result = prepare(self.session, self.out, recover_closed=True)
        self.assertEqual(result["joint_frames"], 1)
        self.assertTrue(result["unverified_tail"])
        self.assertIn("000002.jsonl.gz.partial", result["ignored_raw_files"])
        self.assertIn("000003.jsonl.gz", result["ignored_raw_files"])
        self.assertEqual(result["gaps"]["recording_interrupted"], 1)
        gap = [
            json.loads(x)
            for x in (self.out / "gaps.jsonl").read_text().splitlines()
            if "recording_interrupted" in x
        ][0]
        self.assertIsNone(gap["end_mono_ns"])
        self.assertEqual(dangling.read_bytes(), b"truncated raw")

    def test_recovery_refuses_running_record_lock(self):
        import fcntl

        self.segment(1, [frame("state", CLOCK, CLOCK)])
        with (self.session / "record.lock").open("w") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "active"):
                prepare(self.session, self.out, recover_closed=True)
        self.assertFalse(self.out.exists())

    def test_writer_lock_and_missing_final_shard(self):
        import fcntl

        self.segment(1, [frame("state", CLOCK, CLOCK)])
        with (self.session / "capture-writer.lock").open("w") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "active"):
                prepare(self.session, self.out, recover_closed=True)
        (self.session / "capture.json").write_text(json.dumps({"state": "completed", "closed_segments": 2}))
        with self.assertRaisesRegex(ValueError, "close"):
            prepare(self.session, self.out)
        result = prepare(self.session, self.out, recover_closed=True)
        self.assertEqual(result["expected_closed_segments"], 2)
        self.assertTrue(result["unverified_tail"])

    def test_flat_values_require_advancing_time(self):
        rows = []
        for i in range(23):
            t = CLOCK + i * 5 * MS
            # Keep the joint stream live at its normal 2ms cadence.
            rows.append(frame("imu", t, t, 1 if i < 22 else 2))
        rows.extend(frame("state", CLOCK + i * 2 * MS, CLOCK + i * 2 * MS + 1) for i in range(57))
        self.segment(1, sorted(rows, key=lambda row: row[1]))
        prepare(self.session, self.out, chunk_frames=20)
        parts = self.load()
        valid = np.concatenate([a["imu_valid"] for a in parts])
        self.assertTrue(valid[49] and not valid[51] and valid[55])
        gaps = {json.loads(l)["kind"] for l in (self.out / "gaps.jsonl").read_text().splitlines()}
        self.assertIn("unchanged_imu_values_candidate", gaps)

    def test_coincident_stream_gap_creates_one_new_epoch(self):
        before = [frame(key, CLOCK, CLOCK + i) for i, key in enumerate(("imu", "target", "state"))]
        after = [
            frame(key, CLOCK + 40 * MS, CLOCK + 40 * MS + i)
            for i, key in enumerate(("imu", "target", "state"))
        ]
        self.segment(1, before + after)
        summary = prepare(self.session, self.out)
        self.assertEqual(summary["unanchored_chunks"], 0)
        blocks = self.load()
        self.assertEqual(len(blocks), 2)
        self.assertEqual(sum(int(a["motion_valid"].sum()) for a in blocks), 2)

    def test_diagnostics_survive_no_joint_feedback_and_no_samples(self):
        self.segment(1, [frame("imu", CLOCK, CLOCK), frame("target", CLOCK + 1, CLOCK + 1)])
        for offset, count in ((0, 1), (MS, 0)):
            with self.subTest(offset=offset):
                dest = self.out / str(offset)
                start = CLOCK + offset
                end = start + 100
                result = prepare(self.session, dest, start_ns=start, end_ns=end)
                self.assertEqual(result["coverage"], "no_joint_feedback")
                self.assertEqual(result["joint_frames"], 0)
                self.assertEqual(result["motion_frames"], 0)
                self.assertEqual(result["topic_frames"]["latentos/imu"], count)
                self.assertEqual(result["unanchored_chunks"], count)
                missing = {
                    j["stream"]: j
                    for j in map(json.loads, (dest / "gaps.jsonl").read_text().splitlines())
                    if j["kind"] == "stream_missing"
                }
                self.assertEqual(
                    (missing["state"]["start_mono_ns"], missing["state"]["end_mono_ns"]), (start, end)
                )
                if count:
                    with np.load(dest / "unanchored/000001.npz") as local:
                        self.assertEqual(local["raw_imu"].shape, (1, 10))
                        self.assertEqual(local["raw_target"].shape, (1, 16, 7))
                else:
                    self.assertEqual(len(missing), 4)
