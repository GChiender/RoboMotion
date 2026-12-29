"""Synthetic state, exception and arbitration checks for the offline SDK."""
import time
import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import patch
from Tools.p30w_motion.p30w_cv import Limits, P30W, PreviewBuffer
from sdk_fixture import MemoryLink
from test_motion import wait_until


class StockCandidateTests(unittest.TestCase):
    def test_first_request_and_terminal_zero(self):
        link = MemoryLink()
        with link.motion() as m:
            self.assertTrue(m.publish(8, time.monotonic_ns(), x=.1, yaw=-.18))
            self.assertTrue(wait_until(lambda: bool(link.samples)))
            m.stop()
        self.assertGreaterEqual(len(link.samples), 2)
        self.assertTrue(all(v == (.1,0,-.18) for _,v in link.samples[:-1]))
        self.assertEqual(link.samples[-1][1], (0,0,0))
        with self.assertRaises(RuntimeError):
            with link.motion():
                pass

    def test_invalid_acknowledgement_is_sticky(self):
        for fault in ("nan", "replayed", "boolean", "length", "overflow"):
            with self.subTest(fault=fault):
                link = MemoryLink()
                ok = (0.,0.,0.)
                self.assertTrue(link.buffer.acknowledge(3, ok))
                if fault == "overflow":
                    for i in range(4,19):
                        self.assertTrue(link.buffer.acknowledge(i,ok))
                    self.assertFalse(link.buffer.acknowledge(19,ok))
                else:
                    bad = {"nan":(float("nan"),0,0), "boolean":(True,0,0), "length":(0,0)}
                    self.assertFalse(link.buffer.acknowledge(3 if fault=="replayed" else 4, bad.get(fault,ok)))
                with self.assertRaisesRegex(RuntimeError,"invalid_feedback"):
                    with link.motion():
                        pass
                self.assertEqual(link.samples, ())

    def test_wrong_board_or_missing_authority_cannot_even_start(self):
        for change in (
            dict(authorized=False),
            dict(epoch=""),
            dict(group="stand"),
            dict(transitioning=True),
            dict(estop=True),
            dict(healthy=False),
            dict(manual_override=True),
            dict(owns_control=False),
            dict(authorized=1),
            dict(sample_ns=1),
            dict(silence=True),
            dict(selected=(0.1, 0.0, 0.0)),
            dict(selected=(0.0, 0.0)),
            dict(selected=(0.0, float("nan"), 0.0)),
        ):
            with self.subTest(change=change):
                link = MemoryLink()
                link.override = change
                with self.assertRaises(RuntimeError):
                    with link.motion():
                        pass
                self.assertEqual(link.samples, ())

    def test_second_owner_cannot_compete(self):
        first, second = MemoryLink(), MemoryLink()
        with first.motion():
            with self.assertRaises(RuntimeError):
                with second.motion():
                    pass
        self.assertEqual(second.samples, ())
        with second.motion():
            pass

    def test_ownership_or_mode_change_interrupts_heartbeat(self):
        for reason, change in (
            ("manual_override", dict(manual_override=True)),
            ("board_state", dict(epoch="next-lease")),
            ("board_state", dict(group="stand")),
            ("board_state", dict(estop=True)),
            ("board_state", dict(owns_control=False)),
            ("stale_feedback", dict(sample_ns=1)),
            ("arbiter_mismatch", dict(selected=(0.0, -0.1, 0.0))),
        ):
            with self.subTest(change=change):
                link = MemoryLink()
                with link.motion() as m:
                    m.publish(1, time.monotonic_ns(), y=0.1)
                    self.assertTrue(wait_until(lambda: bool(link.samples), 0.1))
                    link.override = change
                    self.assertTrue(wait_until(lambda: m.snapshot().closed, 0.3))
                    self.assertEqual(m.snapshot().reason, reason)
                    self.assertFalse(m.publish(2, time.monotonic_ns(), x=0.1))
                self.assertEqual(link.samples[-1][1], (0, 0, 0))

    def test_blocked_supervisor_then_stop_never_starts_motion(self):
        from threading import Event

        link = MemoryLink()
        ready, release = Event(), Event()
        normal = link.read
        count = 0

        def delayed():
            nonlocal count
            count += 1
            if count == 2:
                ready.set()
                release.wait(0.4)
            return normal()

        link.read = delayed
        with link.motion() as m:
            m.publish(1, time.monotonic_ns(), x=0.1)
            try:
                self.assertTrue(ready.wait(0.15))
                m.stop()
            finally:
                release.set()
        self.assertEqual([v for _, v in link.samples], [(0, 0, 0)])

    def test_missing_echo_under_changing_commands_expires(self):
        link = MemoryLink()
        link.override = {"selected": (0.0, 0.0, 0.0)}
        with link.motion() as m:
            start = time.monotonic()
            for i in range(40):
                if not m.publish(i, time.monotonic_ns(), x=0.1 + i * 0.001):
                    break
                time.sleep(0.015)
            self.assertTrue(wait_until(lambda: m.snapshot().closed))
            self.assertEqual(m.snapshot().reason, "arbiter_mismatch")
            self.assertLess(time.monotonic() - start, 0.60)
        self.assertEqual(link.samples[-1][1], (0.0, 0.0, 0.0))

    def test_first_echo_at_grace_deadline_is_too_late(self):
        from unittest.mock import patch
        from dataclasses import replace

        clock = [1_000_000_000]
        link = MemoryLink()
        plain = link.read

        def sample():
            # Until 300 ms the downstream arbiter remains neutral, even as
            # the candidate is repeated and fresh camera frames keep arriving.
            axes = link.echo if clock[0] >= 1_300_000_000 else (0.0, 0.0, 0.0)
            link.override["selected"] = axes
            return replace(plain(), sample_ns=clock[0])

        link.read = sample
        with (
            patch("Tools.p30w_motion.p30w_cv.motion.monotonic_ns", lambda: clock[0]),
            patch("Tools.p30w_motion.p30w_cv.latentos.monotonic_ns", lambda: clock[0]),
            link.motion() as m,
        ):
            for i in range(11):
                clock[0] = 1_000_000_000 + i * 30_000_000
                m.publish(i, clock[0], x=0.1)
                self.assertTrue(wait_until(lambda: m.snapshot().sent >= i + 1))
            self.assertTrue(wait_until(lambda: m.snapshot().closed, 0.1))
            self.assertEqual(m.snapshot().reason, "arbiter_mismatch")
        self.assertEqual(len(link.samples), 11)
        self.assertEqual(link.samples[-1][1], (0, 0, 0))

    def test_lost_ownership_while_waiting_for_cv_cannot_be_cleared_later(self):
        link = MemoryLink()
        with link.motion() as m:
            self.assertEqual(link.samples, ())
            link.override = dict(owns_control=False)
            self.assertTrue(wait_until(lambda: m.snapshot().closed, 0.18))
            link.override.clear()
            self.assertFalse(m.publish(1, time.monotonic_ns(), x=0.1))
            self.assertEqual(m.snapshot().reason, "board_state")
        self.assertEqual([v for _, v in link.samples], [(0.0, 0.0, 0.0)])

    def test_missing_feedback_times_out_even_when_camera_and_health_remain_fresh(self):
        link = MemoryLink()
        with link.motion(hold_ms=250) as m:
            self.assertTrue(m.publish(1, time.monotonic_ns(), x=0.1))
            self.assertTrue(wait_until(lambda: bool(link.samples)))
            link.override = dict(silence=True)
            self.assertTrue(wait_until(lambda: m.snapshot().closed, 0.35))
            self.assertEqual(m.snapshot().reason, "stale_feedback")
        self.assertEqual(link.samples[-1][1], (0.0, 0.0, 0.0))

    def test_old_direction_echo_requires_a_new_reversal_command(self):
        from unittest.mock import patch
        from dataclasses import replace

        for reverse_again in (False, True):
            link = MemoryLink()
            clock = [1_000_000_000]
            plain = link.read
            link.read = lambda: replace(plain(), sample_ns=clock[0])
            with (
                self.subTest(reverse_again=reverse_again),
                patch("Tools.p30w_motion.p30w_cv.motion.monotonic_ns", lambda: clock[0]),
                patch("Tools.p30w_motion.p30w_cv.latentos.monotonic_ns", lambda: clock[0]),
                link.motion() as m,
            ):
                link.override = {"silence": True}
                for i, x in enumerate((0.1, -0.1, 0.1 if reverse_again else -0.1)):
                    clock[0] = 1_000_000_000 + i * 20_000_000
                    self.assertTrue(m.publish(i, clock[0], x=x))
                    self.assertTrue(wait_until(lambda: m.snapshot().sent >= i + 1))
                    clock[0] += 10_000_000
                    # In both cases selection reports + / - / +. In only one
                    # case did the sender ask to go forward again.
                    link.buffer.acknowledge(time.time_ns(), (-0.1 if i == 1 else 0.1, 0.0, 0.0))
                clock[0] += 10_000_000
                m.publish(3, clock[0], x=0.1)
                self.assertTrue(wait_until(lambda: m.snapshot().sent >= 4))
                if reverse_again:
                    self.assertIsNone(m.snapshot().reason)
                    self.assertEqual(link.samples[-1][1], (0.1, 0.0, 0.0))
                else:
                    self.assertEqual(m.snapshot().reason, "arbiter_mismatch")
                    self.assertEqual(link.samples[-1][1], (0.0, 0.0, 0.0))


class Feedback(unittest.TestCase):
    def test_axis_direction_survives_rounding(self):
        for x, axes, accepted in [
            (4e-6, (-4e-6, 0., 0.), False),
            (4e-6, (4e-6, 3e-6, 0.), False),
            (.10, (.100001, 0., 0.), False),
            (.08, (.080001, 0., 0.), True),
        ]:
            with self.subTest(axes=axes):
                link = MemoryLink()
                tick = [1_000_000_000]
                read = link.read
                def sample():
                    return replace(read(), sample_ns=tick[0])
                m = P30W(link.buffer, state=sample, limits=Limits(.1, 0., 0., 0.))
                with (patch("Tools.p30w_motion.p30w_cv.motion.monotonic_ns", lambda: tick[0]),
                      patch("Tools.p30w_motion.p30w_cv.latentos.monotonic_ns", lambda: tick[0]), m):
                    m.publish(1, tick[0], x=x)
                    self.assertTrue(wait_until(lambda: m.snapshot().sent >= 1))
                    link.override["selected"] = axes
                    tick[0] += 21_000_000
                    m.publish(2, tick[0], x=x)
                    self.assertTrue(wait_until(lambda: m.snapshot().sent >= 2))
                    self.assertEqual(m.snapshot().reason, None if accepted else "arbiter_mismatch")
                    self.assertEqual(link.samples[-1][1], (x,0.,0.) if accepted else (0.,0.,0.))
                    m.stop()

    def test_new_state_does_not_erase_supervisor_timeout(self):
        for gap in (149_999_999, 150_000_000, 160_000_000):
            with self.subTest(gap=gap):
                link = MemoryLink()
                tick = [1_000_000_000]
                intermediate = Event()
                read = link.read
                def sample():
                    state = read()
                    now = tick[0]
                    if now == 1_100_000_000:
                        intermediate.set()
                        return replace(state, sample_ns=1_000_000_000)
                    return replace(state, sample_ns=now)
                link.read = sample
                with (patch("Tools.p30w_motion.p30w_cv.motion.monotonic_ns", lambda: tick[0]),
                      patch("Tools.p30w_motion.p30w_cv.latentos.monotonic_ns", lambda: tick[0]),
                      link.motion() as m):
                    tick[0] = 1_100_000_000
                    self.assertTrue(intermediate.wait(.5))
                    tick[0] = 1_000_000_000 + gap
                    m.publish(1,tick[0],x=.1)
                    self.assertTrue(wait_until(lambda: bool(link.samples)))
                    self.assertEqual(link.samples[0][1], (.1,0.,0.) if gap < 150_000_000 else (0.,0.,0.))
                    if gap >= 150_000_000:
                        self.assertEqual(m.snapshot().reason, "stale_feedback")
                    m.stop()


class Ordering(unittest.TestCase):
    def test_early_selection_cannot_confirm_a_future_write(self):
        tick = [1_000_000_000]
        link = MemoryLink()
        read = link.read
        link.read = lambda: replace(read(), sample_ns=tick[0])
        append = PreviewBuffer._append
        def interleaved(buffer, axes):
            # An independent acknowledgement arrives before the first write.
            if axes[0] and not link.samples:
                tick[0] += 1_000_000
                buffer.acknowledge(time.time_ns(), axes)
                tick[0] += 1_000_000
            return append(buffer, axes)
        with (patch("Tools.p30w_motion.p30w_cv.motion.monotonic_ns", lambda: tick[0]),
              patch("Tools.p30w_motion.p30w_cv.latentos.monotonic_ns", lambda: tick[0]),
              patch.object(PreviewBuffer, "_append", interleaved), link.motion() as m):
            m.publish(1,tick[0],x=.1)
            self.assertTrue(wait_until(lambda: m.snapshot().sent == 1))
            link.override["silence"] = True
            tick[0] += 21_000_000
            m.publish(2,tick[0],x=.1)
            self.assertTrue(wait_until(lambda: m.snapshot().sent >= 2))
            self.assertEqual(m.snapshot().reason, "arbiter_mismatch")
            self.assertEqual(link.samples[-1][1], (0.,0.,0.))
