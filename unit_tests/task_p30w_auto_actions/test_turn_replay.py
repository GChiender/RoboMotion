"""Offline replay of original wire-format IMU packets, including a yaw wrap at +pi."""

import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import auto_action_sdk


class TurnReplayTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("auto_turn_replay"),
            "缺少动作原始 IMU 独立转角复核",
        )
        import auto_turn_replay

        self.verify = auto_turn_replay.verify_turn_angle
        auto_action_sdk.load_vendor()
        from latentos.codec import ImuData

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "raw.jsonl.gz"
        self.rows = []
        for i in range(751):
            board = 1_000_000_123 + i * 10_000_000
            m = ImuData()
            m.fill_codec_metadata(board)
            progress = min(i / 600, 1)
            angle = math.radians(170 + progress * 90)
            m.quaternion.z, m.quaternion.w = math.sin(angle / 2), math.cos(angle / 2)
            m.angular_velocity.z = math.radians(15) if i < 600 else 0.0
            self.rows.append([board + 10, board + 20, "latentos/imu", m.encode().hex()])
        self.result = dict(
            first_imu_board_ns=1_000_000_123,
            last_imu_board_ns=8_500_000_123,
            target_yaw_deg=90.0,
            measured_yaw_deg=90.0,
            error_deg=0.0,
            gyro_bias_rad_s=0.0,
            imu_settled=True,
            arbiter_zero_observed=True,
        )
        self.save(self.rows)

    def save(self, rows):
        with gzip.open(self.raw, "wt") as dst:
            for row in rows:
                dst.write(json.dumps(row) + "\n")

    def test_wrap_and_read_bounds(self):
        r = self.verify(self.raw, self.result)
        self.assertEqual(r["status"], "verified", r)
        self.assertAlmostEqual(r["measured_yaw_deg"], 90.0, places=4)
        self.assertAlmostEqual(r["gyro_integral_deg"], 90.0, delta=0.1)
        self.assertEqual(r["samples"], 751)
        self.assertEqual(r["issues"], [])

    def test_unverifiable_result_never_succeeds(self):
        for result in [
            None,
            {},
            dict(self.result, first_imu_board_ns=1_000_000_124),
            dict(self.result, measured_yaw_deg=80, error_deg=-10),
            dict(self.result, target_yaw_deg=-90),
            dict(self.result, error_deg=100),
            dict(self.result, imu_settled=False),
            dict(self.result, arbiter_zero_observed=False),
        ]:
            with self.subTest(result=result):
                r = self.verify(self.raw, result)
                self.assertEqual(r["status"], "incomplete")
                self.assertTrue(r["issues"])

    def test_missing_stop_evidence_does_not_complete_a_turn(self):
        partial = dict(self.result)
        partial.pop("arbiter_zero_observed")
        self.assertEqual(self.verify(self.raw, partial)["status"], "incomplete")

    def test_bad_wire_order_gap_or_truncated_file(self):
        for case in ("order", "gap", "truncated", "invalid", "missing"):
            with self.subTest(case=case):
                rows = list(self.rows)
                if case == "order":
                    rows[200], rows[201] = rows[201], rows[200]
                elif case == "gap":
                    del rows[200]
                elif case == "invalid":
                    rows[200] = [*rows[200][:3], "00"]
                self.save(rows)
                if case == "truncated":
                    self.raw.write_bytes(self.raw.read_bytes()[:-32])
                if case == "missing":
                    self.raw.unlink()
                r = self.verify(self.raw, self.result)
                self.assertEqual(r["status"], "incomplete")
                self.assertTrue(r["issues"])

    def test_signed_target_outside_tolerance_independent_of_online_claim(self):
        self.result.update(
            last_imu_board_ns=6_000_000_123, measured_yaw_deg=75.0, error_deg=-15.0
        )
        r = self.verify(self.raw, self.result)
        self.assertEqual(r["status"], "incomplete")
        self.assertAlmostEqual(r["measured_yaw_deg"], 75.0, places=4)


if __name__ == "__main__":
    unittest.main()
