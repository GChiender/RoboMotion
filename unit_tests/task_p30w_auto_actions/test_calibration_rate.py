"""Explicit capped calibration rates through CLI, plant, sealed replay and cohort grouping."""

import contextlib
import gzip
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import test_runner
from test_drive import Clock
from test_turn_control import TurnPlant
import test_precision_replay
import auto_action_turn as turn
import auto_action_data as data
import auto_action_sdk as sdk
from auto_turn_report import summarize


class CalibrationRate(unittest.TestCase):
    def test_desktop_cli_applies_records_and_preserves_requested_rate(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        app = fixture.mod
        with (
            patch.object(app.CLIPS, "active_session", return_value=fixture.s),
            patch.object(
                sdk, "open_controller", return_value=contextlib.nullcontext(MagicMock())
            ),
            patch.object(turn, "execute_turn", return_value={}) as motion,
            patch.object(app, "export", return_value=0) as export,
            patch.dict(os.environ, XDG_RUNTIME_DIR=str(fixture.s)),
            patch("signal.signal"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                rc = app.main(["--turn-deg", "-5", "--turn-rate", "0.11"])
            except SystemExit as exc:
                rc = exc.code
            self.assertEqual(rc, 0)
        self.assertEqual(motion.call_args.kwargs.get("turn_rate"), 0.11)
        saved = json.loads((export.call_args.args[0] / "trial.json").read_text())[
            "schedule"
        ]
        self.assertIsNone(saved["fast_yaw_rad_s"])
        self.assertEqual(saved["slow_yaw_rad_s"], -0.11)

    def test_invalid_inputs_fail_before_transport(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        app = fixture.mod
        with (
            patch.object(app.CLIPS, "active_session") as active,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            for command in [
                ["--run", "原地左转90度"],
                ["--status"],
                ["--turn-deg", "4.9"],
                ["--turn-deg", "-60.1"],
            ]:
                with self.subTest(command=command), self.assertRaises(SystemExit):
                    app.main([*command, "--turn-rate", "0.1"])
            for rate in ["0", "-0.1", "0.04999", "0.13001", "nan", "inf"]:
                with self.subTest(rate=rate), self.assertRaises(SystemExit):
                    app.main(["--turn-deg", "5", "--turn-rate", rate])
            for angle in ("5", "-59.9", "60.1", "-90"):
                with self.subTest(angle=angle), self.assertRaises(SystemExit):
                    app.main(["--turn-deg", angle, "--turn-rate", "0.18"])
            for rate in ("0.13001", "0.17", "0.1799999", "0.180001", "-0.18"):
                with self.subTest(rate=rate), self.assertRaises(SystemExit):
                    app.main(["--turn-deg", "60", "--turn-rate", rate])
            active.assert_not_called()

    def test_plant_ec_and_export_stages_use_signed_custom_schedule(self):
        for angle, magnitude in [(-5, 0.13), (20, 0.05), (60, 0.13), (-60, 0.13), (60, 0.18), (-60, 0.18)]:
            with self.subTest(angle=angle), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                clock = Clock()
                plant = TurnPlant(clock)
                events = []
                name = turn.turn_name(angle)
                begin = clock.t
                result = turn.execute_turn(
                    name,
                    plant,
                    lambda: None,
                    events.append,
                    clock=clock,
                    turn_rate=magnitude,
                )
                self.assertTrue(result["imu_settled"])
                journal = root / "commands.jsonl"
                journal.write_text("".join(json.dumps(r) + "\n" for r in events))
                move = data._commands(journal, begin, clock.t + 1, name)["move"]
                signed = magnitude if angle > 0 else -magnitude
                self.assertEqual([s["target"][2] for s in move["stages"]], [signed])
                arb = root / "arb.gz"
                with gzip.open(arb, "wt") as f:
                    for t in range(
                        move["first_sent_ns"] + 1, move["window_end_ns"], 20_000_000
                    ):
                        f.write(
                            json.dumps(dict(host_mono_ns=t, x=0, y=0, yaw=signed))
                            + "\n"
                        )
                schedule = dict(
                    fast_yaw_rad_s=None,
                    slow_yaw_rad_s=signed,
                    requested_turn_rate_rad_s=magnitude,
                )
                planned = turn.recorded_turn_rates(angle, schedule)
                self.assertFalse(
                    data._move_evidence(arb, move, name, expected_turn_rates=planned)[
                        "issues"
                    ]
                )
                self.assertIn(
                    "unexpected_turn_speed_sequence",
                    data._move_evidence(arb, move, name)["issues"],
                )

    def test_both_sixty_degree_directions_settle_across_inertia_gains_and_late_echo(self):
        from test_drive import ZERO

        class NoCoastPlant(TurnPlant):
            def latest_imu(self):
                dt = (self.clock.t - self.last) / 1e9
                self.last = self.clock.t
                rate = self.gain * self.target[2]
                self.yaw += dt * rate
                return (self.clock.t-10, self.clock.t+98_500, math.remainder(self.yaw, math.tau), rate+.006)

        for plant_type in (TurnPlant, NoCoastPlant):
            for degrees in (-60, 60):
                for gain in (.65, .9, 1.3):
                    with self.subTest(plant=plant_type.__name__, degrees=degrees, gain=gain):
                        clock = Clock()
                        plant = plant_type(clock, gain=gain)
                        # One extra 100 ms before a valid receipt; original 300 ms limit is active.
                        previous = ZERO
                        def echo_delayed(values):
                            nonlocal previous
                            delivered = previous
                            previous = values
                            return delivered
                        plant.arbiter_transform = echo_delayed
                        outcome = turn.execute_turn(turn.turn_name(degrees), plant, lambda: None,
                                                    lambda row: None, clock=clock, turn_rate=.18)
                        self.assertLessEqual(abs(outcome["error_deg"]), 1.0)
                        self.assertTrue(outcome["imu_settled"])
                        self.assertTrue(outcome["arbiter_zero_observed"])

    def test_reports_distinguish_rates_for_same_target(self):
        with tempfile.TemporaryDirectory() as temp:
            session = Path(temp)
            for n, rate in enumerate([0.06544984694978735, 0.1, 0.1]):
                f = test_precision_replay.RepeatabilityTest.make_trial(
                    session, n, 5, 5, True
                )
                file = f / "trial.json"
                record = json.loads(file.read_text())
                record["schedule"] = dict(fast_yaw_rad_s=None, slow_yaw_rad_s=rate)
                file.write_text(json.dumps(record))
                exported = f / "data/export.json"
                out = json.loads(exported.read_text())
                out["sent"]["move"]["stages"][0]["target"][2] = rate
                exported.write_text(json.dumps(out))
            rows = summarize([session])["groups"]
            self.assertEqual(
                [(g["yaw_rates_rad_s"], g["verified"]) for g in rows],
                [([0.06544984694978735], 1), ([0.1], 2)],
            )
