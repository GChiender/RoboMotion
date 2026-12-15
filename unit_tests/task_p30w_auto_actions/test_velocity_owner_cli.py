"""The explicit F710 handover is scoped to a single turn, including interruption."""
import contextlib
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import test_runner

sys.path.insert(0, str(test_runner.APP.parent))
import auto_action_sdk


class OwnerCLI(unittest.TestCase):
    def setUp(self):
        f = test_runner.Runner()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.app, self.session = f.mod, f.s
        self.events = []
        self.exports = []

        @contextlib.contextmanager
        def borrow(session, **options):
            self.assertEqual(session, self.session)
            self.borrow_options = options
            self.events.append("borrow")
            try:
                yield lambda: self.events.append("guard")
            finally:
                self.events.append("restore")

        def export(trial):
            self.exports.append(json.loads((trial / "trial.json").read_text()))
            self.events.append("export")
            return 0

        self.owner = SimpleNamespace(
            temporary_sdk_velocity=borrow, observe_candidates=MagicMock(return_value={"source": "gamepad"}),
            restore_gamepad=MagicMock(return_value={"restored": True}))
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, auto_velocity_owner=self.owner))
        stack.enter_context(patch.dict(os.environ, XDG_RUNTIME_DIR=str(self.session)))
        stack.enter_context(patch("signal.signal"))
        stack.enter_context(patch.object(self.app.CLIPS, "active_session", return_value=self.session))
        stack.enter_context(patch.object(self.app, "export", side_effect=export))
        stack.enter_context(patch.object(self.app.subprocess, "Popen"))
        stack.enter_context(patch.object(auto_action_sdk, "open_controller",
                                        return_value=contextlib.nullcontext(MagicMock())))

    def test_owner_checked_during_turn_and_restored_before_export(self):
        def motion(action, ctrl, health, journal):
            self.events.append("started")
            health()
            self.events.append("done")
            return {"action": action}

        with patch("auto_action_turn.execute_turn", side_effect=motion):
            self.assertEqual(self.app.main(["--borrow-gamepad", "--run", "原地左转90度"]), 0)
        self.assertIn("guard", self.events[self.events.index("started"):self.events.index("done")])
        self.assertEqual(self.events[-2:], ["restore", "export"])
        self.assertTrue(self.exports[0]["borrow_gamepad"])

    def test_interruption_restores_owner(self):
        with patch("auto_action_turn.execute_turn", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.app.main(["--borrow-gamepad", "--run", "原地左转90度"])
        self.assertEqual(self.events[-1], "restore")

    def test_inspect_and_restore_do_not_drive(self):
        with patch.object(self.app, "run_trial") as trial:
            self.assertEqual(self.app.main(["--velocity-sources"]), 0)
            self.owner.observe_candidates.assert_called_once_with(self.session)
            self.owner.restore_gamepad.assert_not_called()
            self.assertEqual(self.app.main(["--restore-gamepad"]), 0)
            self.owner.restore_gamepad.assert_called_once_with(self.session)
            trial.assert_not_called()

    def test_borrow_is_only_valid_for_explicit_turns(self):
        for args in ([], ["--status"], ["--run", "后退"]):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.app.main(["--borrow-gamepad", *args])
        self.assertEqual(self.events, [])
