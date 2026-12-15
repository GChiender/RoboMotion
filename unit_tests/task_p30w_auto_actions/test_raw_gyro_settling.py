"""Raw 200 Hz observations which are invisible to the 10 Hz turn controller."""
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_sdk import load_vendor
from auto_turn_replay import verify_turn_angle
from auto_turn_report import summarize


def raw_turn(path, target, measured, *, shake=False, bias=0.04):
    load_vendor()
    from latentos.codec import ImuData

    first = 3_000_000_000
    with gzip.open(path, "wt") as f:
        for index in range(301):
            t = index / 200
            yaw = measured * min(t, 1.0)
            gyro = bias + (math.radians(measured) if index < 200 else 0)
            if shake and index >= 200:
                phase = math.tau * 10 * (t - 1)
                yaw += .1 * (1 - math.cos(phase))
                gyro += math.radians(.1) * math.tau * 10 * math.sin(phase)
            stamp = first + index * 5_000_000
            m = ImuData()
            m.fill_codec_metadata(stamp)
            m.quaternion.w, m.quaternion.z = math.cos(math.radians(yaw) / 2), math.sin(math.radians(yaw) / 2)
            m.angular_velocity.z = gyro
            f.write(json.dumps([stamp, stamp, "latentos/imu", m.encode().hex()]) + "\n")
    return dict(first_imu_board_ns=first, last_imu_board_ns=stamp, gyro_bias_rad_s=bias,
                target_yaw_deg=target, measured_yaw_deg=measured, error_deg=measured-target,
                imu_settled=True, arbiter_zero_observed=True)


class RawGyroSettling(unittest.TestCase):
    def test_subtick_rotation_inside_angle_band_rejected_even_with_zero_net_gyro(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.gz"
            result = raw_turn(p, 60, 60, shake=True)
            report = verify_turn_angle(p, result, expected_target_deg=60)
            self.assertEqual(report["status"], "incomplete")
            self.assertIn("raw_gyro_did_not_settle", report["issues"])
            self.assertAlmostEqual(math.degrees(report["settling_peak_abs_gyro_rad_s"]), 2 * math.pi)
            self.assertAlmostEqual(report["settling_window_yaw_span_deg"], .2)

    def test_static_biased_gyro_and_missing_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.gz"
            result = raw_turn(p, -60, -60, bias=.04)
            report = verify_turn_angle(p, result, expected_target_deg=-60)
            self.assertEqual(report["status"], "verified", report)
            self.assertAlmostEqual(report["settling_peak_abs_gyro_rad_s"], 0)
            self.assertEqual(report["settling_sample_count"], 101)
            del result["gyro_bias_rad_s"]
            report = verify_turn_angle(p, result, expected_target_deg=-60)
            self.assertIn("missing_or_invalid_gyro_bias", report["issues"])
            self.assertEqual(report["status"], "incomplete")

    def test_previously_sealed_success_with_missing_or_oscillating_raw_is_not_counted(self):
        from test_precision_replay import RepeatabilityTest
        with tempfile.TemporaryDirectory() as tmp:
            trial = RepeatabilityTest.make_trial(Path(tmp), 2, 5, 5, True)
            p = trial / "data/raw.jsonl.gz"
            result = raw_turn(p, 5, 5, shake=True)
            bias = result.pop("gyro_bias_rad_s")
            meta_path = trial / "trial.json"
            meta = json.loads(meta_path.read_text())
            meta["result"] = result
            meta_path.write_text(json.dumps(meta))
            reference = dict(event="turn_reference", board_ns=result["first_imu_board_ns"], gyro_bias_rad_s=bias)
            (trial / "commands.jsonl").write_text(json.dumps(reference) + "\n")
            seal = trial / "data/export.json"
            original = seal.read_bytes()

            def row():
                return summarize([trial])["trials"][0]

            self.assertIn("raw_gyro_did_not_settle", row()["issues"])
            raw_turn(p, 5, 5)
            self.assertTrue(row()["verified"])
            reference["board_ns"] += 1
            (trial / "commands.jsonl").write_text(json.dumps(reference) + "\n")
            self.assertFalse(row()["verified"])
            p.unlink()
            self.assertFalse(row()["verified"])
            self.assertEqual(seal.read_bytes(), original)
