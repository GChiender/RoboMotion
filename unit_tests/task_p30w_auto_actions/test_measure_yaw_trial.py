"""Offline native IMU records. No transport, runner, motion or recording changes.

Verify signed turns at angle wraps, bias and independent disagreement, invalid
bounds, board / host gaps, loss of settling and frozen data. Verify first passages
from frame zero separately from three-turn net yaw, including direction reversal,
a miss just short of a threshold, and gaps. All files temporary.
"""

import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_sdk import CODEC
from measure_yaw_trial import measure_yaw_trial

sys.path.insert(0, str(CODEC))
try:
    from latentos.codec import ImuData
finally:
    sys.path.pop(0)


class TestYawTrial(unittest.TestCase):
    def review(self, target=30, actual=None, fault=None):
        actual = target if actual is None else actual
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.jsonl.gz"
            steps = 7200 if abs(target) == 1080 else 400
            finish = 120 + steps
            with gzip.open(path, "wt", compresslevel=1) as f:
                for i in range(150 if fault == "short" else finish + 121):
                    if fault == "gap" and i in (301, 302):
                        continue
                    board = 1_000_000_000 + i * 5_000_000
                    host = board + 2_000_000_000 + (25_000_000 if fault == "host" and i >= 330 else 0)
                    t = (i - 120) / steps
                    yaw = actual * min(1, max(0, t))
                    speed = math.radians(actual) * 200 / steps
                    rate = speed if 0 < t < 1 else 0
                    if i in (120, finish):
                        rate = speed / 2
                    if fault == "reversal":
                        yaw = 2 * actual * max(0, min(t, 1 - t))
                        rate *= 2 if t < 0.5 else -2 if t > 0.5 else 0
                    if fault == "frozen" and 260 <= i <= 300:
                        yaw = actual * 0.35
                    if fault == "gyro":
                        rate = 0.0
                    if fault == "local":
                        rate += (0.8 if i < 320 else -0.8) if 200 <= i < 440 else 0
                    if (fault == "start" and i < 5) or (fault == "end" and i >= 635):
                        rate = 0.11
                    m = ImuData()
                    m.fill_codec_metadata(board)
                    m.acceleration.z = 9.8 + i * 1e-7
                    m.angular_velocity.z = rate + 0.004
                    q = math.radians(175 + yaw) / 2
                    sign = 1 if i % 2 else -1
                    m.quaternion.w = sign * math.cos(q)
                    m.quaternion.z = sign * math.sin(q)
                    if fault == "payload" and i < 60:
                        m.acceleration.z = 9.8
                        m.quaternion.w, m.quaternion.z = math.cos(q), math.sin(q)
                    if fault == "overflow" and 240 <= i <= 242:
                        m.angular_velocity.z = 1e308
                    if fault == "invalid" and i == 125:
                        m.quaternion.w = float("nan")
                    if fault == "clock" and i == 125:
                        m.quaternion.send_time_ns += 1
                    f.write(json.dumps([board, host, "latentos/imu", m.encode().hex()]) + "\n")
            before = path.read_bytes()
            out = measure_yaw_trial(path, target)
            self.assertEqual(before, path.read_bytes())
        json.dumps(out, allow_nan=False)
        self.assertFalse(out["in_place_verified"])
        return out

    def test_three_turn_first_passages_and_frame_zero(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                out = self.review(1080 * direction)
                self.assertEqual(out["status"], "available", out)
                self.assertAlmostEqual(out["measured_deg"], direction * 1080)
                self.assertAlmostEqual(out["gyro_deg"], direction * 1080)
                angles = [10, 15, 30, 60, 90, 180, 360, 720, 1080]
                self.assertEqual(
                    [x["angle_deg"] for x in out["crossings"]], [direction * a for a in angles]
                )
                for x, a in zip(out["crossings"], angles):
                    elapsed = 0.60 + a / 30
                    self.assertAlmostEqual(x["elapsed_s"], elapsed, places=8)
                    self.assertEqual(x["board_ns"], out["start_board_ns"] + round(elapsed * 1e9))

    def test_never_add_revolutions_from_request(self):
        out = self.review(1080, 1079.999)
        self.assertEqual(out["status"], "available")
        self.assertAlmostEqual(out["measured_deg"], 1079.999)
        self.assertEqual(out["crossings"][-1]["angle_deg"], 720)
        out = self.review(-1080, 360)
        self.assertAlmostEqual(out["measured_deg"], 360)
        self.assertEqual(out["crossings"], [])

    def test_reverse_preserves_first_passages_but_cancels_net_yaw(self):
        for d in (1, -1):
            with self.subTest(direction=d):
                out = self.review(d * 1080, d * 360, "reversal")
                self.assertEqual(out["status"], "available")
                self.assertAlmostEqual(out["measured_deg"], 0)
                self.assertAlmostEqual(out["error_deg"], -1080 * d)
                self.assertEqual(out["crossings"][-1]["angle_deg"], 360 * d)
                self.assertAlmostEqual(out["crossings"][-1]["elapsed_s"], 18.60)

    def test_unreliable_trials_expose_no_crossings(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                out = self.review(sign * 1080, fault="gap")
                self.assertEqual(out["status"], "unavailable")
                self.assertIn("imu_board_gap_or_order", out["issues"])
                self.assertEqual(out["crossings"], [])
        self.assertEqual(self.review(fault="local")["crossings"], [])

    def test_signed_wraps_full_turns_sign_flips(self):
        for angle in (10, 15, 30, 60, 90, 180, 360):
            for sign in (-1, 1):
                with self.subTest(angle=angle, sign=sign):
                    out = self.review(sign * angle)
                    self.assertEqual(out["status"], "available", out)
                    self.assertAlmostEqual(out["measured_deg"], sign * angle)
                    self.assertAlmostEqual(out["gyro_difference_deg"], 0)
                    self.assertEqual(out["samples"], 641)
                    self.assertAlmostEqual(out["duration_s"], 3.2)

    def test_wrong_direction_is_not_fitted_to_target(self):
        out = self.review(360, -358.2)
        self.assertEqual(out["status"], "available")
        self.assertAlmostEqual(out["error_deg"], -718.2)
        self.assertAlmostEqual(out["gyro_deg"], -358.2)

    def test_reject_gaps_noise_frozen_and_gyro_disagreement(self):
        for fault in (
            "gap",
            "host",
            "short",
            "frozen",
            "start",
            "end",
            "invalid",
            "clock",
            "gyro",
            "local",
        ):
            with self.subTest(fault=fault):
                out = self.review(fault=fault)
                self.assertEqual(out["status"], "unavailable", out)
                self.assertIsNone(out["measured_deg"])
                self.assertTrue(out["issues"])

    def test_fresh_envelopes_frozen_values_and_gyro_overflow(self):
        self.assertIn("imu_frozen_payload", self.review(fault="payload")["issues"])
        self.assertEqual(self.review(fault="overflow")["status"], "unavailable")

    def test_reject_unreadable_invalid_and_static(self):
        for target in (None, True, 0, 4, 30, float("inf"), float("nan")):
            out = measure_yaw_trial(None, target)
            self.assertEqual(out["status"], "unavailable")
            json.dumps(out, allow_nan=False)
        self.assertEqual(self.review(actual=0)["status"], "unavailable")
