"""Fixtures mirror ControlLoop.submit, never raw neural-network output."""

from time import monotonic_ns
import unittest
from test_motion import wait_until
from Tools.p30w_motion.p30w_cv import Motion


def receipt(frame, **overrides):
    row = dict(
        kind="frame",
        received_ns=monotonic_ns(),
        frame=frame,
        command="ADVANCE",
        reason="clear",
        door=None,
        visit=None,
        effects=(),
        latency_ns=0,
        late=False,
    )
    row.update(overrides)
    return row


class DecisionTests(unittest.TestCase):
    def test_receipt_capture_and_stop_attribution(self):
        with Motion() as m:
            go = receipt(845)
            self.assertTrue(m.submit(go, forward=0.1, yaw=0.18))
            self.assertTrue(wait_until(lambda: m.snapshot().sent > 0))
            self.assertEqual(m.snapshot().last.capture_ns, go["received_ns"])
            self.assertEqual(m.snapshot().last.axes, (0.1, 0, 0.18))
            blocked = receipt(846, command="STOP", effects=("STOP",), reason="occupied")
            self.assertFalse(m.submit(blocked, forward=0.1))
            self.assertFalse(m.submit(receipt(901), forward=0.1))
        self.assertEqual(m.snapshot().last.axes, (0, 0, 0))
        self.assertEqual(m.snapshot().last.frame, 846)
        self.assertEqual(m.snapshot().last.capture_ns, blocked["received_ns"])

    def test_every_veto_preempts_motion(self):
        for change in (
            dict(kind="tick"),
            dict(command="CROSS"),
            dict(command="STOP"),
            dict(command="UNKNOWN"),
            dict(late=True),
            dict(late=0),
            dict(veto=["person"]),
            dict(reason="wait_clear"),
            dict(request_detour=True),
            dict(status="REVIEW"),
            dict(person=True),
            dict(clear=False),
            dict(visible=False),
            dict(door="A"),
            dict(effects=["ALERT"]),
            dict(effects=["STOP"]),
            dict(actuation=False),
            dict(receiver="in_memory"),
            dict(received_ns=10**18),
            dict(latency_ns=-1),
            dict(latency_ns=True),
            dict(latency_ns=100_000_000),
        ):
            with self.subTest(change=change), Motion() as m:
                self.assertTrue(m.submit(receipt(1), forward=0.1))
                self.assertFalse(m.submit(receipt(2, **change), forward=0.1))
                self.assertFalse(m.submit(receipt(3), forward=0.1))
            self.assertEqual(m.snapshot().last.axes, (0, 0, 0))

    def test_shadow_wrappers_bad_rows_and_reverse_are_never_promoted(self):
        for row in (None, {}, [], {"actuation": False, "brain": receipt(1)}, "ADVANCE"):
            with self.subTest(row=row), Motion() as m:
                self.assertFalse(m.submit(row, forward=0.1))
                self.assertEqual(m.snapshot().reason, "stop")
        for x in (-0.1, 0, True, None, float("nan")):
            with self.subTest(x=x), Motion() as m:
                self.assertFalse(m.submit(receipt(2), forward=x, yaw=0.1))
                self.assertIsNotNone(m.snapshot().reason)
