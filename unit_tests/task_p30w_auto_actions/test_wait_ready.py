"""Wait at the public CLI on a temporary recording; never establish a transport."""

import contextlib
import io
import json
import unittest
from unittest.mock import patch

import test_runner


class WaitReady(unittest.TestCase):
    def setUp(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.app, self.s = fixture.mod, fixture.s
        self.capture = self.s / "capture.json"
        self.gate = self.s / "三路严格稳定监测/当前状态.json"
        self.set_gate(2.27)
        self.stdout = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(self.stdout))
        stack.enter_context(
            patch.object(self.app, "run_trial", side_effect=AssertionError("motion"))
        )
        stack.enter_context(
            patch.object(
                self.app, "exclusive_trial", side_effect=AssertionError("command lock")
            )
        )

    def set_gate(self, seconds):
        gate = json.loads(self.gate.read_text())
        gate.update(window_s=seconds, ready_60s=seconds >= 60)
        self.gate.write_text(json.dumps(gate))

    def invoke(self, wait=True, strict=False):
        return self.app.main(
            [
                "--session",
                str(self.s),
                "--wait-ready" if wait else "--status",
                *(["--strict-60"] if strict else []),
            ]
        )

    def test_live_status_and_wait_accept_the_current_short_window(self):
        for wait in (False, True):
            with (
                self.subTest(wait=wait),
                patch.object(
                    self.app.time, "sleep", side_effect=AssertionError("waited")
                ),
            ):
                self.assertEqual(self.invoke(wait), 0)
        self.assertIn("2.27", self.stdout.getvalue())
        self.assertFalse((self.s / self.app.OUTPUT).exists())

    def test_strict_wait_rechecks_after_reset_then_exits_ready(self):
        durations = iter((1.2, 59.9, 61.3))
        with patch.object(
            self.app.time, "sleep", side_effect=lambda _: self.set_gate(next(durations))
        ) as sleep:
            self.assertEqual(self.invoke(strict=True), 0)
        self.assertEqual(sleep.call_count, 3)
        summary = self.stdout.getvalue()
        for detail in ("2.27", "61.30", "已就绪", str(self.s)):
            self.assertIn(detail, summary)
        self.assertFalse((self.s / self.app.OUTPUT).exists())

    def test_expired_camera_remains_blocking_after_sixty_seconds(self):
        self.set_gate(75)
        path = self.s / "同步影像/video2/0000001.jsonl"
        original = path.read_text()
        path.write_text("")
        with patch.object(
            self.app.time, "sleep", side_effect=lambda _: path.write_text(original)
        ):
            self.assertEqual(self.invoke(), 0)
        self.assertIn("相机", self.stdout.getvalue())

    def test_wait_does_not_transfer_to_replacement_scene(self):
        self.set_gate(0.0)
        path = self.s / "session.json"

        def replace(_):
            meta = json.loads(path.read_text())
            meta["capture_id"] = "different-scene"
            path.write_text(json.dumps(meta))
            gate = json.loads(self.gate.read_text())
            gate.update(session_id="different-scene", window_s=61, ready_60s=True)
            self.gate.write_text(json.dumps(gate))

        with patch.object(self.app.time, "sleep", side_effect=replace):
            with self.assertRaisesRegex(ValueError, "场次"):
                self.invoke()

    def test_closed_capture_exits_despite_recorder_lock(self):
        self.set_gate(0.0)

        def finish(_):
            cap = json.loads(self.capture.read_text())
            cap["state"] = "completed"
            self.capture.write_text(json.dumps(cap))

        with patch.object(self.app.time, "sleep", side_effect=finish) as wait:
            with self.assertRaisesRegex(ValueError, "结束|录制|退出"):
                self.invoke()
        wait.assert_called_once()

    def test_interrupt_is_read_only_and_status_stays_immediate(self):
        with patch.object(
            self.app.time, "sleep", side_effect=KeyboardInterrupt
        ) as wait:
            with self.assertRaisesRegex(ValueError, "2.27"):
                self.invoke(False, strict=True)
            self.assertEqual(self.invoke(strict=True), 130)
        wait.assert_called_once()
        self.assertIn("取消", self.stdout.getvalue())
        self.assertFalse((self.s / self.app.OUTPUT).exists())

    def test_stale_writer_lock_terminates_wait(self):
        self.set_gate(0.0)

        def release(_):
            (self.s / "record.lock").unlink()
            (self.s / "record.lock").touch()

        with patch.object(self.app.time, "sleep", side_effect=release) as wait:
            with self.assertRaisesRegex(ValueError, "采集进程已经退出"):
                self.invoke()
        wait.assert_called_once()

    def test_wait_cannot_be_armed_with_motion(self):
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as err,
        ):
            self.app.main(
                ["--session", str(self.s), "--wait-ready", "--run", "原地左转90度"]
            )
        self.assertEqual(err.exception.code, 2)
        self.assertFalse((self.s / self.app.OUTPUT).exists())
