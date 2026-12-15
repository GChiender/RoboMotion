"""Independent signed IMU targets and repeatability by verified capture."""

import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_sdk import load_vendor
from auto_turn_replay import verify_turn_angle
from auto_turn_report import summarize


class SignedReplayTest(unittest.TestCase):
    def replay(self, target, settled=True, result_target=None):
        load_vendor()
        from latentos.codec import ImuData

        start = 1_000_000_000
        duration = 1.5 if settled else 1.0
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.jsonl.gz"
            with gzip.open(raw, "wt") as stream:
                for i in range(round(duration * 200) + 1):
                    dt = i / 200
                    board = start + i * 5_000_000
                    sample = ImuData()
                    sample.fill_codec_metadata(board)
                    yaw = math.radians(-179 + target * min(1.0, dt))
                    sample.quaternion.z = math.sin(yaw / 2)
                    sample.quaternion.w = math.cos(yaw / 2)
                    sample.angular_velocity.z = math.radians(target) if i < 200 else 0
                    stream.write(
                        json.dumps(
                            [board, board + 7, "latentos/imu", sample.encode().hex()]
                        )
                        + "\n"
                    )
            result = dict(
                target_yaw_deg=target if result_target is None else result_target,
                target_tolerance_deg=min(1.0, abs(target) * 0.2),
                first_imu_board_ns=start,
                last_imu_board_ns=board,
                measured_yaw_deg=target,
                error_deg=0,
                gyro_bias_rad_s=0.0,
                imu_settled=True,
                arbiter_zero_observed=True,
            )
            return verify_turn_angle(raw, result, expected_target_deg=target)

    def test_negative_relative_target_across_wrap(self):
        report = self.replay(-5)
        self.assertEqual(report["status"], "verified", report)
        self.assertAlmostEqual(report["measured_yaw_deg"], -5, places=4)
        self.assertEqual(report["target_tolerance_deg"], 1.0)
        self.assertLess(report["settling_window_yaw_span_deg"], 0.001)

    def test_raw_last_half_second_must_show_settling(self):
        report = self.replay(-5, settled=False)
        self.assertEqual(report["status"], "incomplete")
        self.assertIn("raw_imu_did_not_settle", report["issues"])

    def test_result_cannot_override_selected_target(self):
        report = self.replay(5, result_target=-5)
        self.assertIn("unexpected_target", report["issues"])


class RepeatabilityTest(unittest.TestCase):
    @staticmethod
    def make_trial(session, index, target, measured, good):
        direction = "左" if target > 0 else "右"
        action = f"原地{direction}转{abs(target)}度"
        name = f"{action}_{index:03d}"
        folder = session / "自动补录" / name
        (folder / "data").mkdir(parents=True)
        metadata = dict(
            name=name,
            action=action,
            run_uuid=str(index),
            device="P30W",
            capture_id="same",
            urdf_sha256="urdf",
            target=dict(relative_yaw_deg=target, tolerance_deg=1),
            schedule=dict(
                fast_yaw_rad_s=None, slow_yaw_rad_s=math.copysign(0.07, target)
            ),
            execution_status="finished" if good else "aborted",
        )
        exported = dict(
            name=name,
            run_uuid=str(index),
            capture_id="same",
            status="exported" if good else "incomplete",
            execution_status=metadata["execution_status"],
            sent=dict(
                move=dict(stages=[dict(target=[0, 0, math.copysign(0.07, target)])])
            ),
            turn_angle=dict(
                status="verified",
                target_yaw_deg=target,
                measured_yaw_deg=measured,
                target_tolerance_deg=1,
                issues=[],
            ),
        )
        from test_raw_gyro_settling import raw_turn
        metadata["result"] = raw_turn(folder / "data/raw.jsonl.gz", target, measured)
        (folder / "trial.json").write_text(json.dumps(metadata))
        (folder / "data/export.json").write_text(json.dumps(exported))
        return folder

    def test_pending_export_and_wrong_trial_id_never_count_as_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            first = self.make_trial(session, 0, 5, 5, True)
            (first / "data/export.json").unlink()
            second = self.make_trial(session, 1, 5, 5, True)
            exported = second / "data/export.json"
            data = json.loads(exported.read_text())
            data["run_uuid"] = "foreign"
            exported.write_text(json.dumps(data))
            report = summarize([session, second])
            self.assertEqual(report["groups"][0]["attempted"], 2)
            self.assertEqual(report["groups"][0]["verified"], 0)
            self.assertEqual(
                {tuple(r["issues"]) for r in report["trials"]},
                {("awaiting_export",), ("export_identity_mismatch",)},
            )

    def test_cli_groups_signed_targets_and_keeps_aborts_out_of_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            for i, (target, measured, good) in enumerate(
                [
                    (5, 5.2, True),
                    (5, 4.6, True),
                    (5, 0, False),
                    (-5, -4.9, True),
                ]
            ):
                self.make_trial(session, i, target, measured, good)
            script = (
                Path(__file__).resolve().parents[2]
                / "Tools/p30w_motion/auto_turn_report.py"
            )
            cmd = subprocess.run(
                [sys.executable, str(script), str(session)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(cmd.returncode, 0, cmd.stderr)
            report = json.loads(cmd.stdout)
            groups = {g["target_yaw_deg"]: g for g in report["groups"]}
            self.assertEqual(groups[5]["attempted"], 3)
            self.assertEqual(groups[5]["verified"], 2)
            self.assertAlmostEqual(groups[5]["mean_signed_error_deg"], -0.1)
            self.assertAlmostEqual(groups[5]["max_abs_error_deg"], 0.4)
            self.assertAlmostEqual(
                groups[5]["repeatability_stddev_deg"], 0.424264, places=5
            )
            self.assertIsNone(groups[-5]["repeatability_stddev_deg"])
            self.assertEqual(len(report["trials"]), 4)


if __name__ == "__main__":
    unittest.main()
