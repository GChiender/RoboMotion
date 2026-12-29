"""Public CV API tests. No socket or robot is opened."""

import time
import unittest


def wait_until(predicate, timeout=1.0):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if predicate():
            return True
        time.sleep(0.0005)
    return bool(predicate())


class MotionTests(unittest.TestCase):
    def test_arc_then_stop(self):
        from Tools.p30w_motion.p30w_cv import Motion

        with Motion() as m:
            self.assertTrue(m.publish(11, time.monotonic_ns(), x=0.1, yaw=-0.18))
            self.assertTrue(wait_until(lambda: m.snapshot().last is not None))
            arc = m.snapshot().last
            self.assertEqual((arc.frame, arc.axes), (11, (0.1, 0.0, -0.18)))
            self.assertLessEqual(arc.capture_ns, arc.posted_ns)
            self.assertLessEqual(arc.posted_ns, arc.call_ns)
            self.assertLessEqual(arc.call_ns, arc.returned_ns)
            m.stop()
            self.assertFalse(m.publish(12, time.monotonic_ns(), x=0.1))
        self.assertEqual(m.snapshot().last.axes, (0, 0, 0))
        self.assertEqual(m.snapshot().reason, "stop")
        self.assertTrue(m.snapshot().closed)

    def test_bad_or_stale_observation_disarms_instead_of_holding_speed(self):
        from Tools.p30w_motion.p30w_cv import Motion

        for kind in (
            "expired",
            "before_session",
            "future",
            "repeated_time",
            "old_frame",
            "bad_frame",
            "bad_stamp",
            "nan",
            "inf",
            "above_limit",
            "diagonal",
            "bad_type",
            "huge",
            "zero",
        ):
            with self.subTest(kind=kind), Motion() as m:
                t = time.monotonic_ns()
                self.assertTrue(m.publish(2, t, y=-0.22))
                now = time.monotonic_ns()
                data = {
                    "expired": (3, now - 100_000_000, dict(x=0.1)),
                    "before_session": (3, 1, dict(x=0.1)),
                    "future": (3, now + 1_000_000_000, dict(x=0.1)),
                    "repeated_time": (3, t, dict(x=0.1)),
                    "old_frame": (1, now, dict(x=0.1)),
                    "bad_frame": (True, now, dict(x=0.1)),
                    "bad_stamp": (3, float(now), dict(x=0.1)),
                    "nan": (3, now, dict(x=float("nan"))),
                    "inf": (3, now, dict(yaw=float("inf"))),
                    "above_limit": (3, now, dict(yaw=1.01)),
                    "diagonal": (3, now, dict(x=0.9, y=0.9)),
                    "bad_type": (3, now, dict(y=False)),
                    "huge": (3, now, dict(x=10**500)),
                    "zero": (3, now, {}),
                }
                seq, capture, target = data[kind]
                self.assertFalse(m.publish(seq, capture, **target))
                self.assertFalse(m.publish(4, time.monotonic_ns(), x=0.1))
                self.assertTrue(wait_until(lambda: m.snapshot().closed))
                self.assertEqual(m.snapshot().last.axes, (0, 0, 0))
                self.assertIsNotNone(m.snapshot().reason)

    def test_reusing_a_camera_frame_does_not_extend_its_lifetime(self):
        from Tools.p30w_motion.p30w_cv import Motion

        with Motion() as m:
            self.assertTrue(m.publish(7, time.monotonic_ns(), y=0.3))
            self.assertTrue(wait_until(lambda: m.snapshot().closed))
            self.assertEqual(m.snapshot().reason, "vision_timeout")
            self.assertGreater(m.snapshot().sent, 1)
            self.assertEqual(m.snapshot().last.axes, (0, 0, 0))
            self.assertFalse(m.publish(8, time.monotonic_ns(), x=0.1))

    def test_limit_ellipse_and_disabled_axes(self):
        from Tools.p30w_motion.p30w_cv import Limits, Motion

        for v in (True, 2, -1, float("nan"), float("inf"), None):
            with self.subTest(v=v), self.assertRaises(ValueError):
                Limits(v, 0.2, 0.1, 0.1)
        for vec, ok in (
            ((0.1, 0, -0.18), True),
            ((-0.1, 0, 0), False),
            ((0, 0.2, 0), True),
            ((0.1, 0.1, 0), False),
            ((0.06, -0.16, 0), True),
            ((0, 0, 0.181), False),
        ):
            with self.subTest(vec=vec), Motion(limits=Limits(0.1, 0, 0.2, 0.18)) as m:
                self.assertIs(m.publish(0, time.monotonic_ns(), x=vec[0], y=vec[1], yaw=vec[2]), ok)

    def test_session_boundary_and_startup(self):
        from Tools.p30w_motion.p30w_cv import Motion

        m = Motion()
        captured = time.monotonic_ns()
        self.assertFalse(m.publish(1, captured, x=0.1))
        with m:
            self.assertFalse(m.publish(1, captured, x=0.1))
        m.close()
        self.assertEqual(m.snapshot().sent, 1)
        with self.assertRaises(RuntimeError):
            m.__enter__()
        unused = Motion()
        unused.close()
        self.assertTrue(unused.snapshot().closed)
        self.assertEqual(unused.snapshot().sent, 0)

    def test_deadlines_are_exclusive(self):
        from unittest.mock import patch
        from Tools.p30w_motion.p30w_cv import Motion

        for age, ok in ((99_999_999, True), (100_000_000, False)):
            with (
                self.subTest(age=age),
                patch(
                    "Tools.p30w_motion.p30w_cv.motion.monotonic_ns", return_value=1_000_000_000
                ) as clock,
                Motion() as m,
            ):
                clock.return_value += age
                self.assertIs(m.publish(1, 1_000_000_000, x=0.1), ok)
                if ok:
                    self.assertTrue(wait_until(lambda: m.snapshot().last is not None))
                    self.assertEqual(m.snapshot().last.axes, (0.1, 0, 0))
                    clock.return_value += 1
                    self.assertFalse(m.publish(2, clock.return_value, x=0.05))
                    self.assertEqual(m.snapshot().reason, "vision_timeout")

    def test_control_gap_cannot_be_healed_by_new_frame(self):
        from unittest.mock import patch
        from Tools.p30w_motion.p30w_cv import Motion

        with (
            patch(
                "Tools.p30w_motion.p30w_cv.motion.monotonic_ns", return_value=1_000_000_000
            ) as clock,
            Motion() as m,
        ):
            self.assertTrue(m.publish(1, 1_000_000_000, x=0.1))
            self.assertTrue(wait_until(lambda: m.snapshot().last is not None))
            clock.return_value += 60_000_000
            self.assertFalse(m.publish(2, clock.return_value, x=0.05))
            self.assertEqual(m.snapshot().reason, "control_gap")


class ConcurrentTests(unittest.TestCase):
    def blocked(self):
        from threading import Event
        from Tools.p30w_motion.p30w_cv import Motion

        entered, release, calls = Event(), Event(), []

        class SlowWriter(Motion):
            def _write(self, axes):
                calls.append(axes)
                if len(calls) == 1:
                    entered.set()
                    release.wait(1)

        m = SlowWriter()
        m.__enter__()
        self.addCleanup(m.close)
        self.addCleanup(release.set)
        self.assertTrue(m.publish(1, time.monotonic_ns(), x=0.1))
        self.assertTrue(entered.wait(1))
        return m, release, calls

    def test_only_latest_pending_motion_is_sent(self):
        m, release, calls = self.blocked()
        for i in range(2, 52):
            self.assertTrue(m.publish(i, time.monotonic_ns(), y=i / 100))
        release.set()
        self.assertTrue(wait_until(lambda: len(calls) >= 2))
        self.assertEqual(calls[1], (0, 0.51, 0))
        self.assertEqual(m.snapshot().superseded, 49)

    def test_stop_overtakes_pending_when_first_send_is_blocked(self):
        m, release, calls = self.blocked()
        self.assertTrue(m.publish(2, time.monotonic_ns(), x=-0.1))
        m.stop()
        self.assertFalse(release.is_set())
        self.assertFalse(m.publish(3, time.monotonic_ns(), x=0.1))
        release.set()
        m.close()
        self.assertEqual(calls, [(0.1, 0, 0), (0, 0, 0)])
        self.assertEqual(m.snapshot().superseded, 1)

    def test_failed_close_does_not_claim_zero_sent(self):
        m, release, calls = self.blocked()
        m.stop()
        with self.assertRaises(TimeoutError):
            m.close(timeout=0.001)
        self.assertFalse(m.snapshot().closed)
        self.assertIsNone(m.snapshot().last)
        release.set()
        m.close()
        self.assertEqual(calls[-1], (0, 0, 0))

    def test_write_failure_attempts_only_zero_and_surfaces_the_error(self):
        from Tools.p30w_motion.p30w_cv import Motion

        for fail_zero in (True, False):
            calls = []

            class LostLink(Motion):
                def _write(self, axes):
                    calls.append(axes)
                    if any(axes) or fail_zero:
                        raise OSError("private endpoint detail")

            with self.subTest(fail_zero=fail_zero):
                with self.assertRaises(RuntimeError):
                    with LostLink() as m:
                        m.publish(1, time.monotonic_ns(), yaw=0.1)
                        wait_until(lambda: m.snapshot().closed, 0.25)
                self.assertEqual(calls, [(0, 0, 0.1), (0, 0, 0)])
                self.assertEqual(m.snapshot().sent, int(not fail_zero))
                self.assertTrue(m.snapshot().closed)
                self.assertEqual(m.snapshot().reason, "send_error")
                self.assertNotIn("private", str(m.snapshot()))
                self.assertEqual(m.snapshot().zero_failed, fail_zero)


class SlowCameraTests(unittest.TestCase):
    def test_5hz_frames_can_bridge_but_cannot_start_late(self):
        from Tools.p30w_motion.p30w_cv import Motion

        with Motion(hold_ms=250) as m:
            captured = time.monotonic_ns()
            self.assertTrue(m.publish(1, captured, x=0.1))
            self.assertTrue(wait_until(lambda: m.snapshot().sent >= 6))
            time.sleep(max(0, (captured + 200_000_000 - time.monotonic_ns()) / 1e9))
            t = time.monotonic_ns()
            self.assertTrue(m.publish(2, t, x=0.2))
            self.assertTrue(wait_until(lambda: m.snapshot().last.frame == 2))
            self.assertFalse(m.publish(3, t + 1_000_000_000, x=0.2))
        with Motion(hold_ms=250) as m:
            t = time.monotonic_ns()
            time.sleep(0.101)
            self.assertFalse(m.publish(1, t, x=0.2))
            self.assertEqual(m.snapshot().reason, "invalid_frame")

    def test_loss_timer_may_only_be_shortened_or_explicitly_set_within_cap(self):
        from Tools.p30w_motion.p30w_cv import Motion

        for value in (0, True, None, 1.5, 251):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Motion(hold_ms=value)
        with Motion(hold_ms=25) as m:
            self.assertTrue(m.publish(7, time.monotonic_ns(), x=0.1))
            self.assertTrue(wait_until(lambda: m.snapshot().closed))
            self.assertEqual(m.snapshot().reason, "vision_timeout")


class CadenceTests(unittest.TestCase):
    def test_30fps_new_frame_does_not_queue_behind_redundant_repeat(self):
        from Tools.p30w_motion.p30w_cv import Motion
        from threading import Event
        from unittest.mock import patch

        # Drive 0, 20 and 33 ms deterministically. The writer checks authority
        # at 20 ms, but this check must not spend the 33 ms frame's send slot.
        clock, checks, sent = [1_000_000_000], [], []
        check20 = Event()

        class Probe(Motion):
            def _guard(self):
                checks.append(clock[0])
                if clock[0] == 1_020_000_000:
                    check20.set()

            def _write(self, axes):
                sent.append((clock[0], axes))

        with patch("Tools.p30w_motion.p30w_cv.motion.monotonic_ns", lambda: clock[0]), Probe() as m:
            self.assertTrue(m.publish(1, clock[0], x=0.1))
            self.assertTrue(wait_until(lambda: m.snapshot().sent == 1))
            clock[0] += 20_000_000
            self.assertTrue(check20.wait(0.2))
            clock[0] += 13_000_000
            self.assertTrue(m.publish(2, clock[0], x=0.2))
            self.assertTrue(wait_until(lambda: len(sent) >= 2, 0.1))
            self.assertEqual(sent[1], (1_033_000_000, (0.2, 0.0, 0.0)))
            clock[0] += 40_000_000
            self.assertTrue(wait_until(lambda: len(sent) >= 3))
            self.assertEqual(sent[2], (1_073_000_000, (0.2, 0.0, 0.0)))
            self.assertIn(1_020_000_000, checks)

    def test_50hz_small_wakeup_delays_do_not_accumulate(self):
        from Tools.p30w_motion.p30w_cv import Motion
        from unittest.mock import patch

        base = 2_000_000_000
        now = [base]
        # The late 21 ms dispatch must not move the next nominal slot to 41 ms.
        with patch("Tools.p30w_motion.p30w_cv.motion.monotonic_ns", lambda: now[0]), Motion() as m:
            for i, offset_ms in enumerate((0, 21, 40, 60)):
                now[0] = base + offset_ms * 1_000_000
                self.assertTrue(m.publish(i, now[0], x=0.1))
                self.assertTrue(wait_until(lambda: m.snapshot().sent == i + 1, 0.09), offset_ms)

    def test_long_idle_or_overrun_never_triggers_a_catch_up_burst(self):
        from Tools.p30w_motion.p30w_cv import Motion
        from unittest.mock import patch

        now = [1_000_000_000]
        with patch("Tools.p30w_motion.p30w_cv.motion.monotonic_ns", lambda: now[0]), Motion() as m:
            self.assertTrue(m.publish(1, now[0], x=0.1))
            self.assertTrue(wait_until(lambda: m.snapshot().sent == 1))
            now[0] += 35_000_000
            self.assertTrue(m.publish(2, now[0], x=0.2))
            self.assertTrue(wait_until(lambda: m.snapshot().sent == 2))
            now[0] += 1_000_000
            self.assertTrue(m.publish(3, now[0], x=0.3))
            self.assertFalse(wait_until(lambda: m.snapshot().sent > 2, 0.03))
            now[0] += 10_000_000
            self.assertTrue(wait_until(lambda: m.snapshot().sent == 3, 0.08))


class ShutdownTests(unittest.TestCase):
    def test_cancelled_state_read_cannot_leave_a_dead_writer_accepting_frames(self):
        from Tools.p30w_motion.p30w_cv import Motion

        class Interrupted(Motion):
            def _guard(self):
                raise SystemExit("private exception detail")

        m = Interrupted()
        m.__enter__()
        try:
            self.assertTrue(m.publish(1, time.monotonic_ns(), x=0.05))
            self.assertTrue(wait_until(lambda: m.snapshot().closed))
            self.assertFalse(m.publish(2, time.monotonic_ns(), x=0.05))
            self.assertEqual(m.snapshot().reason, "send_error")
            self.assertEqual(m.snapshot().error, "SystemExit")
            self.assertEqual(m.snapshot().last.axes, (0, 0, 0))
            self.assertGreater(m.snapshot().last.posted_ns, 0)
        finally:
            with self.assertRaises(RuntimeError):
                m.close()

    def test_cancelled_terminal_call_must_fail_close(self):
        from Tools.p30w_motion.p30w_cv import Motion

        class Interrupted(Motion):
            def _write(self, axes):
                if not any(axes):
                    raise SystemExit("private exception detail")

        m = Interrupted()
        with self.assertRaises(RuntimeError):
            with m:
                self.assertTrue(m.publish(1, time.monotonic_ns(), x=0.05))
                self.assertTrue(wait_until(lambda: m.snapshot().sent == 1))
                m.stop()
        self.assertTrue(m.snapshot().closed)
        self.assertEqual(m.snapshot().error, "SystemExit")
        self.assertTrue(m.snapshot().zero_failed)
        self.assertEqual(m.snapshot().last.axes, (0.05, 0.0, 0.0))
        self.assertFalse(m.publish(2, time.monotonic_ns(), x=0.05))
