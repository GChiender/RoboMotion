import contextlib
import gzip
import io
import json
import sys
import unittest
from unittest.mock import MagicMock, patch

import test_data
import test_runner

sys.path.insert(0, str(test_runner.APP.parent))
import auto_action_sdk


class TurnDispatch(unittest.TestCase):
    def test_preview_and_cli_select_feedback_turn_with_imu(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        app = fixture.mod
        preview = io.StringIO()
        with contextlib.redirect_stdout(preview):
            self.assertEqual(app.main([]), 0)
        self.assertIn("原地左转90度", preview.getvalue())
        from auto_action_turn import execute_turn

        completed = dict(
            measured_yaw_deg=90.3,
            target_yaw_deg=90,
            error_deg=0.3,
            imu_settled=True,
            arbiter_zero_observed=True,
        )
        controller = MagicMock()
        with (
            patch.object(app.CLIPS, "active_session", return_value=fixture.s),
            patch.object(
                auto_action_sdk,
                "open_controller",
                return_value=contextlib.nullcontext(controller),
            ) as connect,
            patch(
                "auto_action_turn.execute_turn",
                autospec=execute_turn,
                return_value=completed,
            ) as drive,
            patch.object(app, "export", return_value=0) as export,
            patch.dict("os.environ", XDG_RUNTIME_DIR=str(fixture.s)),
        ):
            self.assertEqual(app.main(["--run", "原地左旋90度"]), 0)
        connect.assert_called_once_with(fixture.s, with_imu=True)
        controller.check_locomotion.assert_called_once()
        self.assertEqual(drive.call_args.args[:2], ("原地左转90度", controller))
        trial = json.loads((export.call_args.args[0] / "trial.json").read_text())
        self.assertEqual(trial["target"]["relative_yaw_deg"], 90)
        self.assertIn("timeout_s", trial["schedule"])
        self.assertEqual(trial["result"], completed)

    def test_enter_walk_checks_capture_and_never_starts_a_trial(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        app = fixture.mod
        with (
            patch.object(app.CLIPS, "active_session", return_value=fixture.s),
            patch(
                "auto_walk_mode.enter_default_walk",
                side_effect=lambda s, health: (health(), {"status": "switched"})[1],
            ) as enter,
            patch.object(app, "run_trial") as run,
            patch.dict("os.environ", XDG_RUNTIME_DIR=str(fixture.s)),
            patch("signal.signal"),
        ):
            self.assertEqual(app.main(["--enter-walk"]), 0)
            self.assertEqual(enter.call_count, 1)
            (fixture.s / "同步影像/video2/0000001.jsonl").unlink()
            with self.assertRaises(ValueError):
                app.main(["--enter-walk"])
            self.assertEqual(enter.call_count, 1)
            run.assert_not_called()

    def test_final_zero_readback_rejects_a_momentary_override(self):
        import tempfile
        import auto_action_data

        self.assertTrue(
            hasattr(auto_action_data, "_turn_stop_receipts"), "缺少转向收尾的原始回读"
        )
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path

            arb = Path(tmp) / "arb.gz"
            for wrong in (False, True):
                with gzip.open(arb, "wt") as f:
                    for ms in range(0, 1000, 20):
                        x = 0.2 if wrong and ms == 880 else 0.0
                        f.write(
                            json.dumps(
                                dict(host_mono_ns=ms * 1_000_000, x=x, y=0, yaw=0)
                            )
                            + "\n"
                        )
                self.assertEqual(
                    auto_action_data._turn_stop_receipts(arb, 1_000_000_000)[
                        "verified"
                    ],
                    not wrong,
                )

    def test_two_stage_command_evidence(self):
        fixture = test_data.DataTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        s = fixture.start
        from auto_action_data import _commands, _move_evidence

        f = fixture.trial / "commands.jsonl"
        rows = []
        for seq, (dt, yaw, phase) in enumerate(
            [(0, 0.25, "move"), (80_000_000, 0.13, "move"), (160_000_000, 0, "post")], 1
        ):
            for event in ["send_attempt", "sent"]:
                rows.append(
                    dict(
                        seq=seq,
                        event=event,
                        x=0,
                        y=0,
                        yaw=yaw,
                        phase=phase,
                        host_mono_ns=s + dt,
                    )
                )
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        v = _commands(f, s, s + 200_000_000, "原地左转90度")
        self.assertEqual(v["invalid"], 0)
        arb = fixture.trial / "arb.gz"

        def readback(middle):
            with gzip.open(arb, "wt") as to:
                for dt, y in [
                    (2, 0.25),
                    (85_000_000, 0.25),
                    (100_000_000, middle),
                    (150_000_000, middle),
                ]:
                    to.write(
                        json.dumps(dict(host_mono_ns=s + dt, x=0, y=0, yaw=y)) + "\n"
                    )
            return _move_evidence(arb, v["move"], "原地左转90度")

        self.assertEqual(readback(0.13)["issues"], [])
        self.assertTrue(readback(-0.13)["issues"])
