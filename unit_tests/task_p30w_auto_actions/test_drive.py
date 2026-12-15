import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_drive import execute

ZERO = (0.0, 0.0, 0.0)


class Clock:
    def __init__(self):
        self.t = 100_000_000_000

    def monotonic_ns(self):
        return self.t

    def time_ns(self):
        return self.t + 900_000_000_000

    def sleep(self, seconds):
        self.t += round(seconds * 1e9)


class Controller:
    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.target = ZERO

    def send(self, *v):
        self.calls.append((self.clock.t, v))
        self.target = v

    def latest(self):
        return (self.clock.t - 1, *self.target)


class DriveTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.ctrl = Controller(self.clock)
        self.events = []

    def execute(self, action="后退", health=lambda: None, log=None):
        return execute(
            action, self.ctrl, health, self.events.append if log is None else log, clock=self.clock
        )

    def test_three_single_short_actions_and_timed_windows(self):
        for action, velocity in (
            ("后退", (-0.1, 0.0, 0.0)),
            ("行进左转", (0.1, 0.0, 0.18)),
            ("行进右转", (0.1, 0.0, -0.18)),
        ):
            with self.subTest(action=action):
                self.setUp()
                report = self.execute(action)
                sent = [r for r in self.events if r["event"] == "sent"]
                self.assertEqual([r["phase"] for r in sent], ["pre"] * 10 + ["move"] * 20 + ["post"] * 10)
                self.assertEqual(
                    [v for _, v in self.ctrl.calls], [ZERO] * 10 + [velocity] * 20 + [ZERO] * 10
                )
                attempts = [r for r in self.events if r["event"] == "send_attempt"]
                self.assertEqual([r["seq"] for r in sent], [r["seq"] for r in attempts])
                self.assertTrue(all(r["host_unix_ns"] == r["host_mono_ns"] + 900_000_000_000 for r in sent))
                self.assertTrue(report["arbiter_zero_observed"])
                self.assertEqual(report["physical_stop_verified"], False)

    def test_pulse_rejects_echo_only_arriving_at_or_after_its_deadline(self):
        for offset_ns in (0, 2_000_000):
            with self.subTest(offset_ns=offset_ns):
                self.setUp()
                start = self.clock.t
                deadline = start + 1_100_000_000
                def latest():
                    if self.clock.t < deadline:
                        return (self.clock.t - 1, *ZERO)
                    self.clock.t = max(self.clock.t, deadline + offset_ns)
                    return (deadline + offset_ns, *self.ctrl.target)
                self.ctrl.latest = latest
                with self.assertRaisesRegex(RuntimeError, "仲裁回读"):
                    self.execute("前进短脉冲")
                self.assertEqual([v for _, v in self.ctrl.calls if v != ZERO], [(0.1, 0.0, 0.0)])
                self.assertEqual(self.ctrl.calls[-1][1], ZERO)

    def test_never_moves_without_fresh_zero_before_start(self):
        self.ctrl.latest = lambda: None
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertTrue(self.ctrl.calls)
        self.assertTrue(all(v == ZERO for _, v in self.ctrl.calls))

    def test_rejects_stale_or_future_samples(self):
        for shift in (-2_000_000_000, 2_000_000_000):
            with self.subTest(shift=shift):
                self.setUp()
                self.ctrl.latest = lambda: (self.clock.t + shift, *ZERO)
                with self.assertRaises(RuntimeError):
                    self.execute()
                self.assertTrue(all(v == ZERO for _, v in self.ctrl.calls))

    def test_no_arbiter_response_stops_within_the_grace_period(self):
        self.ctrl.latest = lambda: (self.clock.t - 1, *ZERO)
        with self.assertRaises(RuntimeError):
            self.execute()
        motions = [t for t, v in self.ctrl.calls if v != ZERO]
        self.assertGreater(len(motions), 0)
        self.assertLessEqual(len(motions), 3)
        self.assertEqual(self.ctrl.calls[-1][1], ZERO)

    def test_override_does_not_continue_sending_nonzero(self):
        def latest():
            v = (0.0, 0.3, 0.0) if self.ctrl.target != ZERO else ZERO
            return (self.clock.t - 1, *v)

        self.ctrl.latest = latest
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(len([v for _, v in self.ctrl.calls if v != ZERO]), 1)
        self.assertEqual(self.ctrl.calls[-1][1], ZERO)

    def test_health_loss_and_keyboard_interrupt_send_zero(self):
        for failure in (RuntimeError, KeyboardInterrupt):
            with self.subTest(failure=failure):
                self.setUp()

                def health():
                    if self.ctrl.target != ZERO:
                        raise failure("stop")

                with self.assertRaises(failure):
                    self.execute(health=health)
                self.assertEqual(self.ctrl.calls[-1][1], ZERO)
                self.assertGreaterEqual(
                    sum(r["phase"] == "abort" and r["event"] == "sent" for r in self.events), 2
                )

    def test_blocked_sender_no_burst_and_error_not_sent(self):
        orig = self.ctrl.send

        def broken(*v):
            if v != ZERO:
                raise OSError("transport")
            orig(*v)

        self.ctrl.send = broken
        with self.assertRaises(OSError):
            self.execute()
        self.assertTrue(any(r["event"] == "send_error" and r["phase"] == "move" for r in self.events))
        self.assertFalse(any(r["event"] == "sent" and r["phase"] == "move" for r in self.events))
        self.assertEqual(self.ctrl.calls[-1][1], ZERO)

    def test_slow_health_check_aborts_before_nonzero(self):
        def health():
            if self.clock.t >= 101_000_000_000:
                self.clock.t += 600_000_000

        with self.assertRaises(RuntimeError):
            self.execute(health=health)
        self.assertTrue(all(v == ZERO for _, v in self.ctrl.calls))
        cleanup = [r["host_mono_ns"] for r in self.events if r["event"] == "sent" and r["phase"] == "abort"]
        self.assertTrue(all(b - a >= 99_000_000 for a, b in zip(cleanup, cleanup[1:])))

    def test_log_failure_cannot_suppress_zero(self):
        def log(row):
            if self.ctrl.target != ZERO:
                raise OSError("disk full")
            self.events.append(row)

        with self.assertRaises(OSError):
            self.execute(log=log)
        self.assertEqual(self.ctrl.calls[-1][1], ZERO)

    def test_stuck_nonzero_on_stop_cannot_be_reported_as_success(self):
        tail = (-0.1, 0.0, 0.0)

        def latest():
            value = tail if self.clock.t >= 103_000_000_000 else self.ctrl.target
            return (self.clock.t - 1, *value)

        self.ctrl.latest = latest
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(self.ctrl.calls[-1][1], ZERO)


if __name__ == "__main__":
    unittest.main()
