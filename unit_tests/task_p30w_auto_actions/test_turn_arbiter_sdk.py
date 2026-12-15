"""Exercise the turn subscriber's original SDK codec and loss-detecting queue offline."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import auto_action_sdk as sdk


class TurnArbiterSdkTests(unittest.TestCase):
    def setUp(self):
        sdk.load_vendor()
        from latentos.codec import Se2VelocityCommandData

        self.codec = Se2VelocityCommandData
        self.clock = [10_000_000_000]
        self.board = 1_800_000_000_000_000_000
        self.started = self.clock[0]
        self.ctl = sdk._Controller(
            SimpleNamespace(velocity_cls=self.codec), None, lambda: None, record_turn_arbiter=True
        )
        self.ctl._imu_reference = self.clock[0], self.board
        p = patch.object(sdk.time, "monotonic_ns", side_effect=lambda: self.clock[0])
        p.start()
        self.addCleanup(p.stop)

    def receive(self, x=0.0, board_delay=0):
        self.clock[0] += 20_000_000
        m = self.codec()
        m.fill_codec_metadata(self.board + self.clock[0] - self.started - board_delay)
        m.x = x
        self.ctl.selected(SimpleNamespace(payload=m.encode()))

    def test_all_frames_in_receive_order_and_no_replay_when_drained(self):
        for value in (0, 0.1, 0):
            self.receive(value)
        rows, last = self.ctl.turn_arbiter_samples()
        self.assertEqual([r[1] for r in rows], [0, 0.1, 0])
        self.assertEqual(last, rows[-1])
        self.assertEqual(self.ctl.turn_arbiter_samples(), ([], last))

    def test_one_invalid_frame_then_valid_zero_cannot_hide_fault(self):
        self.receive()
        self.ctl.selected(SimpleNamespace(payload=b"x"))
        self.receive()
        with self.assertRaisesRegex(RuntimeError, "仲裁"):
            self.ctl.turn_arbiter_samples()

    def test_queue_overflow_forces_abort(self):
        for _ in range(sdk.TURN_ARBITER_CAPACITY + 2):
            self.receive()
        with self.assertRaisesRegex(RuntimeError, "溢出"):
            self.ctl.turn_arbiter_samples()

    def test_out_of_order_then_newer_frame_cannot_hide_fault(self):
        self.receive()
        self.receive(board_delay=900_000_000)
        self.receive()
        with self.assertRaisesRegex(RuntimeError, "仲裁"):
            self.ctl.turn_arbiter_samples()
