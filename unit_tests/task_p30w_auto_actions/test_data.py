import gzip
import json
import runpy
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/p30w_motion"))
OLD = ROOT / "unit_tests/task_p30w_action_clips/test_export.py"
FRAME = struct.Struct("<4sBBHQbqddd")
TOPIC = "latentos/mc/se2_velocity_command"


class DataTests(unittest.TestCase):
    def setUp(self):
        fixture = runpy.run_path(str(OLD))["Export"]()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.session = fixture.s
        self.start, self.end = fixture.a, fixture.e
        self.trial = self.session / "auto" / "reverse"
        self.trial.mkdir(parents=True)
        self.trial_info = dict(
            name="后退_002",
            start_ns=self.start,
            end_ns=self.end,
            capture_id="capture-1",
            source=".",
            execution_status="finished",
        )
        (self.session / "session.json").write_text(json.dumps(dict(capture_id="capture-1")))
        (self.trial / "trial.json").write_text(json.dumps(self.trial_info))
        self.write_commands()
        self.telemetry = fixture.rows
        self.write_arb([-0.1] * 5)

    def write_commands(self, target=(-0.1, 0.0, 0.0), offset_ns=1, post_ns=None):
        with (self.trial / "commands.jsonl").open("w") as f:
            sends = [("move", offset_ns, target)]
            if post_ns is not None:
                sends.append(("post", post_ns, (0.0, 0.0, 0.0)))
            for seq, (phase, offset, values) in enumerate(sends, 1):
                for event in ("send_attempt", "sent"):
                    row = dict(
                        event=event,
                        seq=seq,
                        phase=phase,
                        host_mono_ns=self.start + offset,
                        host_unix_ns=self.start + offset + 10,
                        x=values[0],
                        y=values[1],
                        yaw=values[2],
                    )
                    f.write(json.dumps(row) + "\n")

    def write_arb(self, values):
        rows = list(self.telemetry)
        for i, velocity in enumerate(values):
            vector = velocity if isinstance(velocity, tuple) else (velocity, 0.0, 0.0)
            h = self.start + i * 40_000_000
            frame = FRAME.pack(b"LOCD", 1, 0, 0, 0xA5A0714C5AD2F368, 1, h + 30_000_000, *vector)
            rows.append([h - 20_000_000, h, TOPIC, frame.hex()])
        with gzip.open(self.session / "raw/000001.jsonl.gz", "wt") as out:
            for row in sorted(rows, key=lambda row: row[1]):
                out.write(json.dumps(row) + "\n")

    def export(self):
        from auto_action_data import export_trial

        return export_trial(self.session, self.trial)

    def test_timestamps_origin_and_idempotence(self):
        r = self.export()
        self.assertEqual("exported", r["status"])
        self.assertEqual(5, r["arbitrated"]["nonzero"])
        p = self.trial / "data" / "arbitrated_se2.jsonl.gz"
        with gzip.open(p, "rt") as f:
            first = json.loads(next(f))
        self.assertEqual(
            (self.start, self.start - 20_000_000, self.start + 30_000_000),
            tuple(first[k] for k in ("host_mono_ns", "host_unix_ns", "send_time_ns")),
        )
        self.assertEqual(-0.1, first["x"])
        self.assertEqual(-0.1, FRAME.unpack(bytes.fromhex(first["wire_hex"]))[-3])
        self.assertTrue((self.trial / "data/video0.mjpg").stat().st_size)
        before = p.stat().st_mtime_ns
        self.assertEqual(r, self.export())
        self.assertEqual(before, p.stat().st_mtime_ns)

    def test_arbitrated_reverse_must_have_correct_direction(self):
        self.write_arb([0.1] * 5)
        r = self.export()
        self.assertEqual("incomplete", r["status"])
        self.assertEqual(0, r["move_evidence"]["matched"])
        self.assertGreater(r["move_evidence"]["conflicting"], 0)

    def test_forward_turn_success_all_components_and_later_zeros(self):
        self.trial_info["action"] = "行进右转"
        (self.trial / "trial.json").write_text(json.dumps(self.trial_info))
        target = (0.1, 0.0, -0.18)
        self.write_commands(target, offset_ns=20_000_000, post_ns=100_000_000)
        self.write_arb([0.0, target, target, 0.0, 0.0])
        r = self.export()
        self.assertEqual("exported", r["status"])
        self.assertEqual(2, r["move_evidence"]["matched"])
        self.assertFalse(r["move_evidence"]["issues"])

    def test_forward_and_yaw_must_be_on_same_arbitrated_sample(self):
        self.trial_info["action"] = "行进左转"
        (self.trial / "trial.json").write_text(json.dumps(self.trial_info))
        self.write_commands((0.1, 0.0, 0.18))
        self.write_arb([(0.1, 0.0, 0.0), (0.0, 0.0, 0.18)] * 2 + [(0.1, 0.0, 0.0)])
        r = self.export()
        self.assertEqual("incomplete", r["status"])
        self.assertEqual(0, r["move_evidence"]["matched"])

    def test_target_only_pre_or_post_does_not_qualify(self):
        self.write_commands(offset_ns=20_000_000, post_ns=100_000_000)
        self.write_arb([-0.1, 0.0, 0.0, -0.1, -0.1])
        r = self.export()
        self.assertEqual("incomplete", r["status"])
        self.assertEqual((0, 2), (r["move_evidence"]["matched"], r["move_evidence"]["samples"]))
        self.assertEqual(
            [self.start + 20_000_000, self.start + 100_000_000], r["move_evidence"]["host_window_ns"]
        )

    def test_correct_then_opposite_does_not_qualify(self):
        self.write_arb([0, -0.1, 0.1, 0, 0])
        self.assertEqual("incomplete", self.export()["status"])

    def test_zero_arbitration_is_distinct_from_missing(self):
        self.write_arb([0.0] * 5)
        r = self.export()
        self.assertEqual(5, r["arbitrated"]["samples"])
        self.assertTrue(r["arbitrated"]["zero_only"])
        self.assertEqual("incomplete", r["status"])

    def test_missing_arbitration(self):
        self.write_arb([])
        r = self.export()
        self.assertEqual(0, r["arbitrated"]["samples"])
        self.assertFalse(r["arbitrated"]["zero_only"])
        self.assertEqual("incomplete", r["status"])

    def test_missing_actual_command_log(self):
        (self.trial / "commands.jsonl").unlink()
        self.assertEqual("incomplete", self.export()["status"])

    def test_unsealed_is_retryable(self):
        p = self.session / "raw/000001.jsonl.gz"
        p.rename(p.with_suffix(".gz.partial"))
        self.assertEqual("pending", self.export()["status"])
        self.assertFalse((self.trial / "data").exists())
        p.with_suffix(".gz.partial").rename(p)
        self.assertEqual("exported", self.export()["status"])

    def test_gap_is_labeled_on_host_and_board(self):
        self.write_arb([-0.1])
        r = self.export()
        self.assertEqual("incomplete", r["status"])
        self.assertEqual({"arbitration_boundary": 1}, r["arbitrated"]["issues"])

    def test_source_mismatch(self):
        self.trial_info["capture_id"] = "other-robot-session"
        (self.trial / "trial.json").write_text(json.dumps(self.trial_info))
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse((self.trial / "data").exists())

    def test_missing_command_outcome_is_recorded(self):
        with (self.trial / "commands.jsonl").open("a") as f:
            f.write(json.dumps(dict(event="send_attempt", seq=2)) + "\n")
        self.assertEqual("incomplete", self.export()["status"])

    def test_damaged_export_is_not_reused(self):
        self.export()
        (self.trial / "data/video0.mjpg").unlink()
        with self.assertRaises(ValueError):
            self.export()

    def test_stale_sent_log_is_not_reused(self):
        self.export()
        (self.trial / "commands.jsonl").unlink()
        with self.assertRaises(ValueError):
            self.export()

    def test_interrupted_execution_remains_incomplete(self):
        self.trial_info["execution_status"] = "aborted"
        (self.trial / "trial.json").write_text(json.dumps(self.trial_info))
        self.assertEqual("incomplete", self.export()["status"])


if __name__ == "__main__":
    unittest.main()
