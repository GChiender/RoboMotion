"""Exercise both gate profiles through each control entry using isolated transports."""

import contextlib
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import test_runner

sys.path.insert(0, str(test_runner.APP.parent))
import auto_action_sdk


class ControlGateOptions(unittest.TestCase):
    def setUp(self):
        self.fixture = test_runner.Runner()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.app, self.s = self.fixture.mod, self.fixture.s
        self.gate_path = self.s / "三路严格稳定监测/当前状态.json"
        self.shorten_while_running = False
        self.validated = []
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.connector = stack.enter_context(
            patch.object(
                auto_action_sdk,
                "open_controller",
                side_effect=lambda *_: contextlib.nullcontext(MagicMock()),
            )
        )
        self.enter_walk = stack.enter_context(
            patch("auto_walk_mode.enter_default_walk", side_effect=self.mock_walk)
        )
        stack.enter_context(
            patch.object(self.app, "execute_motion", side_effect=self.mock_move)
        )
        stack.enter_context(patch.object(self.app, "export", return_value=0))
        stack.enter_context(patch.object(self.app.subprocess, "Popen"))
        stack.enter_context(patch.dict(os.environ, XDG_RUNTIME_DIR=str(self.s)))
        stack.enter_context(patch("signal.signal"))

    def set_window(self, seconds, certified=None):
        state = json.loads(self.gate_path.read_text())
        state.update(
            window_s=seconds,
            ready_60s=seconds >= 60 if certified is None else certified,
        )
        self.gate_path.write_text(json.dumps(state))

    def during(self, kind, health):
        if self.shorten_while_running:
            self.set_window(59.95)
        health()
        self.validated.append(kind)

    def mock_walk(self, session, health):
        self.during("walk", health)
        return {"status": "already_locomotion"}

    def mock_move(self, action, controller, health, log):
        self.during("run", health)
        return {"test": True}

    def test_default_both_entries_and_callbacks_accept_short_window(self):
        self.set_window(0.24)
        self.assertEqual(self.app.main(["--session", str(self.s), "--enter-walk"]), 0)
        self.assertEqual(self.app.main(["--session", str(self.s), "--run", "后退"]), 0)
        self.assertEqual(self.validated, ["walk", "run"])

    def test_strict_both_entries_block_before_transport(self):
        for seconds, certified in [(59.99, True), (60.18, False)]:
            self.set_window(seconds, certified)
            for args in [["--enter-walk"], ["--run", "后退"]]:
                with (
                    self.subTest(args=args, seconds=seconds),
                    self.assertRaises(ValueError),
                ):
                    self.app.main(["--session", str(self.s), "--strict-60", *args])
        self.connector.assert_not_called()
        self.enter_walk.assert_not_called()

    def test_strict_keeps_gate_inside_walk_and_motion(self):
        self.shorten_while_running = True
        for args in [["--enter-walk"], ["--run", "后退"]]:
            with self.subTest(args=args):
                self.set_window(62)
                with self.assertRaises(ValueError):
                    self.app.main(["--session", str(self.s), "--strict-60", *args])
        self.assertEqual(self.enter_walk.call_count, 1)
        self.assertEqual(self.connector.call_count, 1)
        self.assertEqual(self.validated, [])
