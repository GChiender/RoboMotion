"""The calibrated left turn is explicit and cannot join the stock cohort."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import test_runner
import test_precision_replay
import auto_action_sdk as sdk
import auto_action_turn as turn
from auto_turn_report import summarize
from auto_turn_replay import verify_turn_angle
from test_raw_gyro_settling import raw_turn


class SettledAngleCLI(unittest.TestCase):
    def run_calibrated_cli(self, options, profile, degrees=60):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        app = fixture.mod
        with (
            patch.object(app.CLIPS, "active_session", return_value=fixture.s),
            patch.object(sdk, "open_controller", return_value=contextlib.nullcontext(MagicMock())),
            patch.object(turn, "execute_turn", return_value={"control_profile": profile}) as execute,
            patch.object(app, "export", return_value=0) as export,
            patch.dict(os.environ, XDG_RUNTIME_DIR=str(fixture.s)),
            patch("signal.signal"),
        ):
            self.assertEqual(app.main(["--turn-deg", str(degrees), "--turn-rate", "0.18", "--settled-angle", *options]), 0)
        schedule = json.loads((export.call_args.args[0] / "trial.json").read_text())["schedule"]
        return execute.call_args.kwargs, schedule

    def test_cli_selects_and_records_calibrated_profile(self):
        kwargs, schedule = self.run_calibrated_cli([], "settled_angle_v1")
        self.assertEqual(kwargs, {"turn_rate": .18, "settled_angle": True})
        self.assertEqual(schedule["control_profile"], "settled_angle_v1")
        self.assertEqual(schedule["calibration_run_uuid"], "8e80c0b55ddf45b3882288c8300b70e1")

    def test_explicit_v2_reaches_controller_and_records_both_calibration_trials(self):
        kwargs, schedule = self.run_calibrated_cli(["v2"], "settled_angle_v2")
        self.assertEqual(kwargs, {"turn_rate": .18, "settled_angle": "settled_angle_v2"})
        self.assertEqual(schedule["control_profile"], "settled_angle_v2")
        self.assertEqual(schedule["calibration_run_uuids"], ["8e80c0b55ddf45b3882288c8300b70e1",
                                                           "6da1c734e39a480b8968cc161fac42ce"])

    def test_invalid_combinations_rejected_before_opening_session(self):
        app = test_runner.load()
        with patch.object(app.CLIPS, "active_session") as active, contextlib.redirect_stderr(io.StringIO()):
            for args in (["--status"], ["--turn-deg", "-60", "--turn-rate", ".18"],
                         ["--turn-deg", "60", "--turn-rate", ".13"], ["--turn-deg", "60"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    app.main([*args, "--settled-angle"])
            active.assert_not_called()

    def test_right_v2_passes_signed_rate_and_uses_only_right_source_trials(self):
        kwargs, schedule = self.run_calibrated_cli(["v2"], "settled_angle_v2", -60)
        self.assertEqual(kwargs, {"turn_rate": .18, "settled_angle": "settled_angle_v2"})
        self.assertEqual(schedule["slow_yaw_rad_s"], -.18)
        self.assertEqual(schedule["calibration_run_uuids"], ["6fdb2dd9e8a149be8a7057980140ca39",
                                                            "908d6622e6774f398765d510f25eb062"])

    def test_report_separates_profiles_and_detects_profile_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i in range(4):
                folder = test_precision_replay.RepeatabilityTest.make_trial(root, i, 60, 60, True)
                path = folder / "trial.json"
                meta = json.loads(path.read_text())
                meta["schedule"] = {"fast_yaw_rad_s": None, "slow_yaw_rad_s": .18,
                                    "requested_turn_rate_rad_s": .18}
                if i:
                    meta["schedule"]["control_profile"] = "settled_angle_v1"
                if i == 1:
                    meta["result"]["control_profile"] = "settled_angle_v1"
                if i == 3:
                    meta["schedule"]["control_profile"] = meta["result"]["control_profile"] = "settled_angle_v2"
                path.write_text(json.dumps(meta))
                path = folder / "data/export.json"
                exported = json.loads(path.read_text())
                exported["sent"]["move"]["stages"][0]["target"][2] = .18
                path.write_text(json.dumps(exported))
            report = summarize([root])
        groups = {g["control_profile"]: g for g in report["groups"]}
        self.assertEqual(groups["standard"]["attempted"], 1)
        self.assertEqual(groups["settled_angle_v1"]["attempted"], 2)
        self.assertEqual(groups["settled_angle_v2"]["attempted"], 1)
        self.assertIn("control_profile_mismatch", report["trials"][2]["issues"])
        self.assertNotIn("unknown_control_profile", report["trials"][3]["issues"])
        self.assertIn("unverified_settled_angle_release", report["trials"][3]["issues"])

    def test_raw_verifier_requires_one_second_since_journaled_zero_request(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, log = root / "raw.gz", root / "commands.jsonl"
            result = raw_turn(raw, 60, 60)
            result.update(control_profile="settled_angle_v1", first_post_zero_send_ns=1002,
                          end_mono_ns=1_000_001_003)
            def verify(elapsed, journal_profile="settled_angle_v1"):
                result["release_board_ns"] = result["last_imu_board_ns"] - elapsed
                events = [
                    {"event": "turn_release", "control_profile": journal_profile,
                     "board_ns": result["release_board_ns"], "host_mono_ns": 1000},
                    {"event": "send_attempt", "phase": "post", "seq": 17, "host_mono_ns": 1001},
                    {"event": "sent", "phase": "post", "seq": 17, "host_mono_ns": 1003,
                     "x": 0, "y": 0, "yaw": 0},
                ]
                log.write_text("".join(json.dumps(e) + "\n" for e in events))
                return verify_turn_angle(raw, result, expected_target_deg=60, journal_path=log)
            report = verify(900_000_000)
            self.assertIn("settled_angle_zero_dwell_too_short", report["issues"])
            self.assertEqual(verify(1_000_000_000)["status"], "verified")
            result["first_post_zero_send_ns"] = 1004
            self.assertIn("unverified_settled_angle_release", verify(1_000_000_000)["issues"])
            result.update(first_post_zero_send_ns=1002, control_profile="settled_angle_v2")
            self.assertIn("unverified_settled_angle_release", verify(1_000_000_000)["issues"])
            self.assertEqual(verify(1_000_000_000, "settled_angle_v2")["status"], "verified")
