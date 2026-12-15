"""Relative-angle CLI, bounded motion, and independent command evidence (no transport)."""

import contextlib
import gzip
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import test_runner
from test_drive import Clock, ZERO
from test_turn_control import TurnPlant

sys.path.insert(0, str(test_runner.APP.parent))
import auto_action_data
import auto_action_sdk
import auto_action_turn as turn


class SignedTurns(unittest.TestCase):
    def test_cli_signed_target_creates_distinct_trial_with_signed_metadata(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        app = fixture.mod
        with (
            patch.object(app.CLIPS, "active_session", return_value=fixture.s),
            patch.object(auto_action_sdk, "open_controller", return_value=contextlib.nullcontext(MagicMock())) as connect,
            patch.object(turn, "execute_turn", return_value={}) as motion,
            patch.object(app, "export", return_value=0) as export,
            patch.dict(os.environ, XDG_RUNTIME_DIR=str(fixture.s)),
            patch("signal.signal"),
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    rc = app.main(["--turn-deg", "-2.5"])
                except SystemExit as exc:
                    rc = exc.code
            self.assertEqual(rc, 0, "合法角度必须能从桌面入口上报并执行")
        self.assertEqual(motion.call_args.args[0], "原地右转2.5度")
        connect.assert_called_once_with(fixture.s, with_imu=True)
        path = export.call_args.args[0]
        self.assertEqual(path.name, "原地右转2.5度_001")
        record = json.loads((path / "trial.json").read_text())
        self.assertEqual(record["target"]["relative_yaw_deg"], -2.5)
        self.assertEqual(record["target"]["tolerance_deg"], 0.5)

    def test_bounds_rejected_before_session_or_transport(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        with patch.object(fixture.mod.CLIPS, "active_session") as capture:
            for value in ("0", "-0.9", "1.05", "-90.1", "nan", "inf"):
                with self.subTest(value=value), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    fixture.mod.main(["--turn-deg", value])
            capture.assert_not_called()

    def test_settled_signed_angles_cross_wrap_in_both_directions(self):
        for degrees in (-90, -40, -5, -1.1, -1, 1, 1.5, 5, 20, 20.1, 65, 89.9):
            with self.subTest(degrees=degrees):
                clock = Clock()
                start_degrees = math.copysign(179.8, degrees)
                plant = TurnPlant(clock, attitude_deg=start_degrees)
                name = f"原地{'左' if degrees > 0 else '右'}转{abs(degrees):g}度"
                report = turn.execute_turn(name, plant, lambda: None, lambda row: None, clock=clock)
                tolerance = 3 if abs(degrees) == 90 else min(1., abs(degrees) * .2)
                measured = math.degrees(plant.yaw) - start_degrees
                self.assertAlmostEqual(report["measured_yaw_deg"], measured)
                self.assertLessEqual(abs(measured-degrees), tolerance)
                self.assertEqual(report["target_tolerance_deg"], tolerance)
                self.assertEqual(report["target_yaw_deg"], degrees)
                self.assertTrue(report["imu_settled"] and report["arbiter_zero_observed"])
                self.assertEqual(plant.commands[-1][1], ZERO)
                self.assertTrue(all(x == y == 0 and 0 <= math.copysign(1, degrees) * z <= .25 for _, (x,y,z) in plant.commands))

    def test_one_degree_stall_reverse_and_false_heading_abort_to_zero(self):
        for fault in ("stall", "reverse", "gyro_stuck"):
            with self.subTest(fault=fault):
                clock = Clock()
                plant = TurnPlant(clock, gain={"stall": 0, "reverse": -1, "gyro_stuck": 1}[fault])
                if fault == "gyro_stuck":
                    plant.imu_transform = lambda row: (*row[:3], .006)
                events = []
                with self.assertRaises(RuntimeError):
                    turn.execute_turn("原地右转1度", plant, lambda: None, events.append, clock=clock)
                self.assertEqual(plant.commands[-1][1], ZERO)
                self.assertFalse(events[-1]["imu_settled"])

    def test_small_turn_export_requires_its_own_signed_rate(self):
        clock = Clock()
        plant = TurnPlant(clock)
        events = []
        start = clock.t
        name = "原地右转5度"
        turn.execute_turn(name, plant, lambda: None, events.append, clock=clock)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            journal = path / "commands.jsonl"
            journal.write_text("".join(json.dumps(r)+"\n" for r in events))
            move = auto_action_data._commands(journal, start, clock.t+1, name)["move"]
            self.assertEqual(len(move["stages"]), 1)
            window = move["stages"][0]
            with gzip.open(path/"arbitration.gz", "wt") as out:
                for stamp in range(window["first_sent_ns"] + 1, window["window_end_ns"], 20_000_000):
                    out.write(json.dumps(dict(host_mono_ns=stamp, x=0, y=0, yaw=window["target"][2]))+"\n")
            self.assertEqual(auto_action_data._move_evidence(path/"arbitration.gz", move, name)["issues"], [])
            self.assertIn("unexpected_turn_speed_sequence", auto_action_data._move_evidence(path/"arbitration.gz", move, "原地左转5度")["issues"])
