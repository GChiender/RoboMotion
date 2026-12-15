"""Timing and arbitration faults around the single early-zero edge. No device I/O."""
import unittest

from test_drive import Clock, ZERO
from test_settled_angle import RecoilPlant
from auto_action_turn import execute_turn

MS = 1_000_000
TICK = 100 * MS


class DelayedArbiterPlant(RecoilPlant):
    """Sample the selected input independently, then expose the callback queue 20 ms later."""
    def __init__(self, clock):
        super().__init__(clock)
        self.drive_deg_per_s = 16.0
        self.final_offset_deg = -1.4
        self.next_rx = clock.t - 30 * MS
        self.latest_rx = None
        self.deliveries = []
        self.flash_foreign = False
        self.stuck_at_drive = False
        self.cached_imu = None
        self.cached_at = None

    def latest_imu(self):
        # Reading twice at the same host instant returns the same received native packet.
        if self.cached_at != self.clock.t:
            self.cached_imu = super().latest_imu()
            self.cached_at = self.clock.t
        return self.cached_imu

    def turn_arbiter_samples(self):
        ready = []
        while self.next_rx <= self.clock.t - 20 * MS:
            stamp = self.next_rx
            self.next_rx += 5 * MS
            values = next((v for t, v in reversed(self.commands) if t <= stamp - 15*MS), ZERO)
            if self.release_ns is not None:
                if self.flash_foreign and self.release_ns - 20*MS < stamp < self.release_ns:
                    values = (.1, 0., .18)
                if self.stuck_at_drive and self.release_ns <= stamp < self.release_ns + 360*MS:
                    values = (0., 0., .18)
            self.latest_rx = (stamp, *values)
            ready.append(self.latest_rx)
            self.deliveries.append((self.clock.t, self.latest_rx))
        return ready, self.latest_rx


class LateClock(Clock):
    def __init__(self):
        super().__init__()
        self.wake_late = lambda interval: False
        self.late_at = None
        self.extra_sleep_ns = 210 * MS

    def sleep(self, seconds):
        super().sleep(seconds)
        if self.late_at is None and self.wake_late(seconds):
            self.t += self.extra_sleep_ns
            self.late_at = self.t


class ZeroEdgeScheduling(unittest.TestCase):
    def setUp(self):
        self.clock = LateClock()
        self.plant = DelayedArbiterPlant(self.clock)
        self.events = []

    def execute(self):
        return execute_turn("原地左转60度", self.plant, lambda: None, self.events.append,
                            clock=self.clock, turn_rate=.18, settled_angle="settled_angle_v2")

    def assert_positive_spacing_and_zero_latch(self, allow_schedule_delay=False):
        drives = [(t,v) for t,v in self.plant.commands if v != ZERO]
        self.assertTrue(drives)
        self.assertEqual({v for _,v in drives}, {(0.,0.,.18)})
        intervals = [b[0]-a[0] for a,b in zip(drives, drives[1:])]
        if allow_schedule_delay:
            self.assertTrue(all(TICK <= dt <= TICK + 50*MS for dt in intervals), intervals)
        else:
            self.assertTrue(all(dt == TICK for dt in intervals), intervals)
        release = self.plant.release_ns
        self.assertIsNotNone(release)
        self.assertTrue(all(v == ZERO for t,v in self.plant.commands if t >= release))
        return release, drives[-1][0]

    def test_off_grid_zero_and_queued_samples_from_before_zero(self):
        result = self.execute()
        release,last_drive = self.assert_positive_spacing_and_zero_latch()
        self.assertTrue(result["imu_settled"])
        self.assertGreater(release, last_drive)
        self.assertLess(release-last_drive, TICK)
        self.assertGreaterEqual(result["zero_request_yaw_deg"], 61.38459)
        self.assertLess(result["zero_request_yaw_deg"], 61.38460 + self.plant.drive_deg_per_s*.011)
        self.assertTrue(any(delivery > release and rx[0] < release and rx[3] == .18
                            for delivery,rx in self.plant.deliveries))
        self.assertTrue(any(delivery > release and rx[0] > release and rx[3] == 0
                            for delivery,rx in self.plant.deliveries))

    def test_fault_in_reordered_delivery_is_not_hidden_by_later_zero(self):
        self.plant.flash_foreign = True
        with self.assertRaisesRegex(RuntimeError, "仲裁"):
            self.execute()
        release,last_drive = self.assert_positive_spacing_and_zero_latch()
        self.assertLess(release-last_drive, TICK)
        self.assertTrue(any(delivery > release and rx[0] < release and rx[1] == .1
                            for delivery,rx in self.plant.deliveries))
        self.assertEqual(self.events[-1]["event"], "turn_incomplete")

    def test_unconfirmed_zero_aborts_after_grace_and_never_reenergizes(self):
        self.plant.stuck_at_drive = True
        with self.assertRaisesRegex(RuntimeError, "仲裁"):
            self.execute()
        release,_ = self.assert_positive_spacing_and_zero_latch()
        abort = next(e for e in self.events if e.get("event") == "sent" and e.get("phase") == "abort")
        self.assertLessEqual(abort["host_mono_ns"] - release, 420*MS)
        self.assertFalse(self.events[-1]["imu_settled"])

    def test_late_fine_poll_aborts_without_a_catchup_drive(self):
        self.clock.wake_late = lambda dt: dt < .05 and self.plant.deg > 58 and self.plant.release_ns is None
        with self.assertRaises(RuntimeError):
            self.execute()
        release,_ = self.assert_positive_spacing_and_zero_latch()
        self.assertIsNotNone(self.clock.late_at)
        self.assertEqual(release, self.clock.late_at)
        self.assertFalse(any(t >= self.clock.late_at and v != ZERO for t,v in self.plant.commands))

    def test_bounded_fine_poll_jitter_crossing_send_deadline_never_compresses_drives(self):
        self.clock.extra_sleep_ns = 35*MS
        self.clock.wake_late = lambda dt: (
            dt < .05 and 58 < self.plant.deg < 60.7 and self.plant.target != ZERO
            and self.clock.t - self.plant.commands[-1][0] >= 80*MS
        )
        result = self.execute()
        release,_ = self.assert_positive_spacing_and_zero_latch(allow_schedule_delay=True)
        self.assertTrue(result["imu_settled"])
        self.assertIsNotNone(self.clock.late_at)
        drives_after_late_wake = [t for t,v in self.plant.commands if v != ZERO and t >= self.clock.late_at]
        self.assertTrue(drives_after_late_wake)
        self.assertLessEqual(drives_after_late_wake[0], release - 1)

    def test_stale_imu_during_fine_poll_causes_only_zeros(self):
        reads = []
        first_drive = lambda: next((t for t,v in self.plant.commands if v != ZERO),None)
        def stale(row):
            drive = first_drive()
            if drive is not None and self.plant.release_ns is None and self.plant.deg > 58:
                if reads or (self.clock.t-drive) % TICK:
                    reads.append(self.clock.t)
                    return row[0] - 250*MS, row[1], row[2], row[3]
            return row
        self.plant.imu_transform = stale
        with self.assertRaisesRegex(RuntimeError, "IMU"):
            self.execute()
        release,_ = self.assert_positive_spacing_and_zero_latch()
        self.assertTrue(reads)
        self.assertEqual(release, reads[0])
        self.assertFalse(any(t >= reads[0] and v != ZERO for t,v in self.plant.commands))

    def test_imu_expiring_between_observation_and_nonzero_sdk_call_blocks_that_send(self):
        for slow_event in ("turn_imu", "send_attempt"):
            with self.subTest(slow_event=slow_event):
                self.setUp()
                delayed_at = []
                def logger(row):
                    self.events.append(row)
                    if (not delayed_at and row["event"] == slow_event and self.plant.target != ZERO
                            and 60.7 < self.plant.deg < 61.1
                            and self.clock.t - self.plant.commands[-1][0] == TICK):
                        delayed_at.append(self.clock.t)
                        self.clock.t += 45*MS  # Below the scheduler limit, above the native IMU freshness limit.
                with self.assertRaisesRegex(RuntimeError, "IMU"):
                    execute_turn("原地左转60度", self.plant, lambda: None, logger, clock=self.clock,
                                 turn_rate=.18, settled_angle="settled_angle_v2")
                self.assertEqual(len(delayed_at), 1)
                release,_ = self.assert_positive_spacing_and_zero_latch()
                self.assertEqual(release, delayed_at[0] + 45*MS)
                self.assertFalse(any(t >= delayed_at[0] and v != ZERO for t,v in self.plant.commands))

    def test_last_regular_drive_before_fine_region_does_not_compress_next_positive(self):
        delayed_at = []
        def logger(row):
            self.events.append(row)
            if (not delayed_at and row["event"] == "send_attempt" and row.get("phase") == "move"
                    and 57.5 < self.plant.deg < 57.7):
                delayed_at.append(self.clock.t)
                self.clock.t += 35*MS
        result = execute_turn("原地左转60度", self.plant, lambda: None, logger, clock=self.clock,
                              turn_rate=.18, settled_angle="settled_angle_v2")
        self.assertEqual(len(delayed_at), 1)
        self.assertTrue(result["imu_settled"])
        self.assert_positive_spacing_and_zero_latch(allow_schedule_delay=True)

    def test_zero_transport_ack_failure_retries_only_zero(self):
        failed = []
        sent = self.plant.send
        def send(*v):
            if not failed and self.plant.target != ZERO and v == ZERO:
                failed.append(self.clock.t)
                raise RuntimeError("uncertain zero delivery")
            sent(*v)
        self.plant.send = send
        with self.assertRaisesRegex(RuntimeError, "uncertain zero delivery"):
            self.execute()
        release,_ = self.assert_positive_spacing_and_zero_latch()
        self.assertEqual(release,failed[0])
        self.assertGreaterEqual(sum(v == ZERO for t,v in self.plant.commands if t >= release), 1)
        self.assertEqual(self.events[-1]["event"], "turn_incomplete")
