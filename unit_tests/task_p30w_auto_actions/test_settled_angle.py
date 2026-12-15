"""Exercise signed 60° calibrated release and settle checks through the control loop."""

import math
import unittest
from collections import deque
from unittest.mock import patch
from types import SimpleNamespace

from test_drive import Clock, ZERO
from test_turn_control import TurnPlant
from auto_action_turn import execute_turn
import auto_action_sdk as sdk


class RecoilPlant(TurnPlant):
    def __init__(self, clock):
        super().__init__(clock)
        self.deg = 0.0
        self.release_ns = None
        self.release_deg = None
        self.overshoot_deg = 0.7
        self.final_offset_deg = -1.89
        self.tail_delay_s = 0.0
        self.drive_deg_per_s = 6.0
        self.raw = deque(maxlen=256)
        self.raw_transform = lambda row: row

    def send(self, *target):
        if self.release_ns is None and self.target != ZERO and target == ZERO:
            self.release_ns, self.release_deg = self.clock.t, self.deg
        super().send(*target)

    def latest_imu(self):
        dt = (self.clock.t - self.last) / 1e9
        self.last = self.clock.t
        old_deg = self.deg
        if self.release_ns is not None:
            elapsed = max(0.0, (self.clock.t - self.release_ns) / 1e9 - self.tail_delay_s)
            peak_fraction = min(1.0, elapsed / 0.1)
            recoil_fraction = min(1.0, max(0.0, (elapsed - 0.1) / 0.4))
            self.deg = (self.release_deg + self.overshoot_deg * peak_fraction
                        + (self.final_offset_deg - self.overshoot_deg) * recoil_fraction)
        elif self.target != ZERO:
            self.deg += self.drive_deg_per_s * dt
        rate = math.radians((self.deg - old_deg) / dt) if dt else 0.0
        yaw = math.remainder(math.radians(160 + self.deg), math.tau)
        for index in range(round(dt / .005)):
            ago = self.clock.t - (round(dt * 1e9) - (index + 1) * 5_000_000)
            angle = old_deg + (self.deg - old_deg) * (index + 1) / round(dt / .005)
            row = (ago - 1, ago + 1, math.remainder(math.radians(160 + angle), math.tau), rate)
            self.raw.append(self.raw_transform(row))
        return self.imu_transform((self.clock.t - 1, self.clock.t + 1, yaw, rate))

    def turn_imu_window(self, end):
        return tuple(r for r in self.raw if end - 500_000_000 <= r[1] <= end)


class SettledAngleTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.plant = RecoilPlant(self.clock)
        self.events = []

    def run_turn(self, action="原地左转60度", rate=0.18, **flags):
        return execute_turn(action, self.plant, lambda: None, self.events.append,
                            clock=self.clock, turn_rate=rate, **flags)

    def test_accepts_only_after_one_second_and_reports_release_peak_final(self):
        report = self.run_turn(settled_angle=True)
        self.assertEqual(report["control_profile"], "settled_angle_v1")
        self.assertAlmostEqual(report["zero_request_yaw_deg"], self.plant.release_deg)
        self.assertAlmostEqual(report["peak_yaw_deg"], self.plant.release_deg + 0.7)
        self.assertGreater(report["peak_yaw_deg"] - report["measured_yaw_deg"], 2.5)
        self.assertLessEqual(abs(report["error_deg"]), 1.0)
        self.assertTrue(report["imu_settled"] and report["arbiter_zero_observed"])
        self.assertGreaterEqual(self.clock.t - self.plant.release_ns, 1_000_000_000)
        self.assertEqual({v[2] for _, v in self.plant.commands}, {0.0, 0.18})
        self.assertTrue(all(v == ZERO for t, v in self.plant.commands if t >= self.plant.release_ns))
        decision = next(e for e in self.events if e["event"] == "turn_release")
        self.assertAlmostEqual(decision["release_threshold_deg"], 61.89 - 6 * 0.05)
        self.assertAlmostEqual(decision["release_offset_deg"], 1.89)

    def test_profiles_accept_only_explicit_supported_selections(self):
        import auto_action_turn as turn

        self.assertIsNone(turn.resolve_settled_angle(False))
        self.assertEqual(turn.resolve_settled_angle(True), "settled_angle_v1")
        for profile in ("settled_angle_v1", "settled_angle_v2"):
            self.assertEqual(turn.resolve_settled_angle(profile), profile)
        for invalid in (None, 0, 1, "", "settled_angle_V2"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                self.run_turn(settled_angle=invalid)
        self.assertEqual(self.plant.commands, [])

    def test_v2_zeroes_at_window_center_between_motor_ticks_under_either_recorded_loss(self):
        for loss in (1.8907692, 0.8784298):
            with self.subTest(loss=loss):
                self.setUp()
                self.plant.final_offset_deg = -loss
                report = self.run_turn(settled_angle="settled_angle_v2")
                release = next(e for e in self.events if e["event"] == "turn_release")
                self.assertEqual(report["control_profile"], "settled_angle_v2")
                self.assertAlmostEqual(release["release_window_low_deg"], 60.8907692)
                self.assertAlmostEqual(release["release_window_high_deg"], 61.8784298)
                self.assertAlmostEqual(release["release_threshold_deg"], 61.3845995)
                self.assertAlmostEqual(release["measured_yaw_deg"], 61.44)
                self.assertEqual(release["release_window_status"], "in_window")
                self.assertEqual(release["release_decision_tick"], "fine_poll")
                self.assertLessEqual(release["release_sample_age_ms"], 20)
                self.assertAlmostEqual(report["release_window_margin_deg"], 61.8784298 - 61.44)
                self.assertLessEqual(abs(report["error_deg"]), 1.0)
                self.assertGreaterEqual(report["settling_raw_samples"], 100)
                moving = [t for t, v in self.plant.commands if v != ZERO]
                self.assertTrue(all(b - a == 100_000_000 for a, b in zip(moving, moving[1:])))
                self.assertLess(self.plant.release_ns - moving[-1], 100_000_000)
                self.assertTrue(all(v == ZERO for t, v in self.plant.commands
                                    if t >= self.plant.release_ns))

    def test_v2_skips_window_and_stops_at_once_then_measures_actual_final_angle(self):
        for loss, within_tolerance in ((1.8907692, True), (.8784298, False)):
            with self.subTest(loss=loss):
                self.setUp()
                self.plant.drive_deg_per_s = 55.27
                self.plant.final_offset_deg = -loss
                if within_tolerance:
                    report = self.run_turn(settled_angle="settled_angle_v2")
                else:
                    with self.assertRaisesRegex(RuntimeError, "停稳.*容差"):
                        self.run_turn(settled_angle="settled_angle_v2")
                    report = self.events[-1]
                self.assertEqual(report["release_window_status"], "missed_above_window")
                self.assertAlmostEqual(report["zero_request_yaw_deg"], 61.9024)
                self.assertAlmostEqual(report["release_window_margin_deg"], 61.8784298 - 61.9024)
                self.assertEqual(report["imu_settled"], within_tolerance)
                self.assertTrue(all(v == ZERO for t, v in self.plant.commands
                                    if t >= self.plant.release_ns))

    def test_right_v2_uses_right_recoil_and_signed_angles(self):
        for loss in (0.8243405121269234, 2.07257764977669):
            with self.subTest(loss=loss):
                self.setUp()
                self.plant.drive_deg_per_s = -6.0
                self.plant.overshoot_deg = -0.7
                self.plant.final_offset_deg = loss
                result = self.run_turn("原地右转60度", settled_angle="settled_angle_v2")
                release = next(e for e in self.events if e["event"] == "turn_release")
                self.assertAlmostEqual(release["release_window_low_deg"], 61.07257764977669)
                self.assertAlmostEqual(release["release_window_high_deg"], 61.82434051212692)
                self.assertEqual(release["release_window_basis"], "directional_progress_deg")
                self.assertAlmostEqual(release["release_threshold_deg"], -61.44845908095181)
                self.assertAlmostEqual(release["release_progress_deg"], 61.50)
                self.assertEqual(release["release_window_status"], "in_window")
                self.assertEqual(release["release_decision_tick"], "fine_poll")
                self.assertAlmostEqual(result["zero_request_yaw_deg"], -61.50)
                self.assertAlmostEqual(result["peak_yaw_deg"], -62.20)
                self.assertAlmostEqual(result["error_deg"], result["measured_yaw_deg"] + 60.)
                self.assertLessEqual(abs(result["error_deg"]), 1.0)
                self.assertGreaterEqual(result["settling_raw_samples"], 100)
                self.assertGreaterEqual(self.clock.t - self.plant.release_ns, 1_000_000_000)
                self.assertEqual({v for _, v in self.plant.commands}, {ZERO, (0., 0., -.18)})
                self.assertTrue(all(v == ZERO for t, v in self.plant.commands if t >= self.plant.release_ns))
                drives = [t for t, v in self.plant.commands if v != ZERO]
                self.assertTrue(all(b - a == 100_000_000 for a, b in zip(drives, drives[1:])))

    def test_right_v2_skips_window_and_latches_zero_even_when_motion_settles_in_band(self):
        self.plant.drive_deg_per_s = -55.27
        self.plant.overshoot_deg = -0.7
        self.plant.final_offset_deg = 2.07257764977669
        report = self.run_turn("原地右转60度", settled_angle="settled_angle_v2")
        release = next(e for e in self.events if e["event"] == "turn_release")
        self.assertEqual(release["release_window_status"], "missed_above_window")
        self.assertAlmostEqual(release["release_progress_deg"], 61.9024)
        self.assertAlmostEqual(release["release_window_margin_deg"], 61.82434051212692 - 61.9024)
        self.assertTrue(report["imu_settled"])
        self.assertAlmostEqual(report["zero_request_yaw_deg"], -61.9024)
        self.assertTrue(all(v == ZERO for t, v in self.plant.commands if t >= self.plant.release_ns))

    def test_right_v2_rejects_motion_to_the_left_and_only_sends_zero_after_fault(self):
        with self.assertRaisesRegex(RuntimeError, "反向旋转"):
            self.run_turn("原地右转60度", settled_angle="settled_angle_v2")
        self.assertFalse(any(e["event"] == "turn_release" for e in self.events))
        self.assertTrue(all(v == ZERO for t, v in self.plant.commands if t >= self.plant.release_ns))

    def test_right_v2_zeroes_at_exact_upper_boundary_and_flags_missed_trigger(self):
        # Measure a representable sample, then place the boundary exactly on it.
        # Preserve the threshold so both simulations take the same control ticks.
        def run_right():
            self.setUp()
            self.plant.drive_deg_per_s = -6.
            self.plant.overshoot_deg = -.7
            self.plant.final_offset_deg = 1.5
            return self.run_turn("原地右转60度", settled_angle="settled_angle_v2")

        high = run_right()["release_progress_deg"]
        release = next(e for e in self.events if e["event"] == "turn_release")
        low = 2 * abs(release["release_threshold_deg"]) - high
        with patch("auto_action_turn.v2_release_window", return_value=(low, high)):
            report = run_right()
        self.assertEqual(report["release_window_margin_deg"], 0.)
        self.assertEqual(report["release_window_status"], "missed_above_window")
        self.assertTrue(all(v == ZERO for t, v in self.plant.commands if t >= self.plant.release_ns))

    def test_right_v2_limits_peak_and_rebound_after_zero(self):
        for peak_offset, final_offset, reason in ((-2.5, 1.5, "过冲上限"), (-.7, 3.3, "反向旋转")):
            with self.subTest(reason=reason):
                self.setUp()
                self.plant.drive_deg_per_s = -6.
                self.plant.overshoot_deg = peak_offset
                self.plant.final_offset_deg = final_offset
                with self.assertRaisesRegex(RuntimeError, reason):
                    self.run_turn("原地右转60度", settled_angle="settled_angle_v2")
                self.assertFalse(self.events[-1]["imu_settled"])
                self.assertTrue(all(v == ZERO for t, v in self.plant.commands
                                    if t >= self.plant.release_ns))

    def test_v2_late_journal_cannot_send_drive_using_expired_fine_poll_imu(self):
        stalls = []

        def log(event):
            self.events.append(event)
            if (not stalls and event["event"] == "send_attempt" and event["phase"] == "move"
                    and self.plant.deg > 58):
                self.clock.sleep(.03)
                stalls.append(self.clock.t)

        with self.assertRaisesRegex(RuntimeError, "IMU"):
            execute_turn("原地左转60度", self.plant, lambda: None, log, clock=self.clock,
                         turn_rate=.18, settled_angle="settled_angle_v2")
        self.assertEqual(self.plant.release_ns, stalls[0])
        self.assertTrue(all(v == ZERO for t, v in self.plant.commands if t >= stalls[0]))

    def test_legacy_retains_reverse_motion_guard(self):
        with self.assertRaisesRegex(RuntimeError, "反向旋转"):
            self.run_turn()
        self.assertLess(self.plant.release_deg, 61.0)
        self.assertEqual(self.plant.commands[-1][1], ZERO)

    def test_high_instantaneous_speed_has_bounded_lead_and_ceases_drive_by_cap(self):
        self.plant.drive_deg_per_s = 16.0
        report = self.run_turn(settled_angle=True)
        release = next(e for e in self.events if e["event"] == "turn_release")
        self.assertAlmostEqual(release["release_threshold_deg"], 61.89 - math.degrees(0.234) * .05)
        self.assertGreater(report["zero_request_yaw_deg"], 62.0)
        above_cap = {e["host_mono_ns"] for e in self.events if e["event"] == "turn_imu"
                     and (e["measured_yaw_deg"] or 0) >= 62}
        self.assertTrue(all(v == ZERO for t, v in self.plant.commands if t in above_cap))

    def test_waits_for_late_rebound_after_temporarily_quiet_overshoot(self):
        self.plant.tail_delay_s = 0.7
        report = self.run_turn(settled_angle=True)
        self.assertTrue(report["imu_settled"])
        self.assertLessEqual(abs(report["error_deg"]), 1)

    def test_reversal_before_zero_aborts(self):
        def reverse_while_driving(row):
            if self.plant.deg > 55 and self.plant.release_ns is None:
                host, board, yaw, _ = row
                return host, board, yaw - math.radians(2.0), math.radians(-10)
            return row

        self.plant.imu_transform = reverse_while_driving
        with self.assertRaisesRegex(RuntimeError, "反向旋转"):
            self.run_turn(settled_angle=True)
        self.assertIsNone(self.events[-1]["zero_request_yaw_deg"])
        self.assertEqual(self.plant.commands[-1][1], ZERO)

    def test_quiet_out_of_band_stops_without_waiting_for_global_timeout(self):
        self.plant.final_offset_deg = 0.0
        with self.assertRaisesRegex(RuntimeError, "停稳.*容差"):
            self.run_turn(settled_angle=True)
        self.assertLess(self.clock.t - self.plant.release_ns, 2_000_000_000)
        self.assertFalse(self.events[-1]["imu_settled"])

    def test_out_of_envelope_after_zero_aborts(self):
        self.plant.overshoot_deg = 2.5
        with self.assertRaisesRegex(RuntimeError, "超过"):
            self.run_turn(settled_angle=True)
        self.assertGreater(self.events[-1]["peak_yaw_deg"], 63.5)
        self.assertEqual(self.plant.commands[-1][1], ZERO)

    def test_fresh_imu_required_after_zero(self):
        self.plant.imu_transform = lambda row: None if self.plant.release_ns else row
        with self.assertRaisesRegex(RuntimeError, "IMU"):
            self.run_turn(settled_angle=True)
        self.assertFalse(self.events[-1]["imu_settled"])
        self.assertEqual(self.plant.commands[-1][1], ZERO)

    def test_raw_pulse_missed_by_control_ticks_keeps_sending_zero_until_it_leaves_window(self):
        spikes = []

        def pulse(row):
            if self.plant.release_ns and row[1] - 1 == self.plant.release_ns + 855_000_000:
                spikes.append(row[1])
                return (*row[:3], math.radians(2.18))
            return row

        self.plant.raw_transform = pulse
        result = self.run_turn(settled_angle=True)
        self.assertEqual(len(spikes), 1)
        self.assertGreater(result["last_imu_board_ns"] - spikes[0], 500_000_000)
        self.assertGreaterEqual(result["settling_raw_samples"], 100)
        self.assertLessEqual(result["settling_peak_abs_gyro_rad_s"], math.radians(2))

    def test_missing_raw_stream_prevents_acceptance(self):
        self.plant.turn_imu_window = lambda end: ()
        with self.assertRaises(RuntimeError):
            self.run_turn(settled_angle=True)
        self.assertFalse(self.events[-1]["imu_settled"])
        self.assertTrue(all(v == ZERO for t, v in self.plant.commands if t >= self.plant.release_ns))

    def test_rejects_uncalibrated_direction_angle_or_rate_before_sending(self):
        with self.assertRaises(ValueError):
            self.run_turn("原地右转60度", 0.18, settled_angle=True)
        for action, rate in (("原地右转30度", 0.18), ("原地左转30度", 0.13),
                             ("原地左转60度", 0.13), ("原地右转60度", 0.13), ("原地左转60度", None)):
            for selection in (True, "settled_angle_v2"):
                with self.subTest(action=action, rate=rate, selection=selection), self.assertRaises(ValueError):
                    self.run_turn(action, rate, settled_angle=selection)
        self.assertEqual(self.plant.commands, [])


class RawWindowSdkTest(unittest.TestCase):
    def test_raw_window_keeps_boundary_and_exact_endpoint_despite_newer_callbacks(self):
        ctl = sdk._Controller(None, None, lambda: None, record_turn_arbiter=True)
        ctl._imu_reference = (1_000_000_000, 2_000_000_000)
        sample = SimpleNamespace(payload=b"")
        with (patch.object(sdk.time, "monotonic_ns") as now,
              patch.object(sdk, "decode_imu_heading") as decode):
            for i in range(1, 140):
                now.return_value = 1_000_000_000 + 5_010_000 * i
                decode.return_value = (2_000_000_000 + 5_010_000 * i, .01, .02)
                ctl.imu(sample)
            end = 2_000_000_000 + 5_010_000 * 137
            rows = ctl.turn_imu_window(end)
            self.assertEqual(rows[-1][1], end)
            self.assertLessEqual(rows[0][1], end - 500_000_000)
            self.assertGreater(rows[1][1], end - 500_000_000)
            self.assertEqual(ctl.turn_imu_window(end + 1), ())
            decode.side_effect = ValueError("bad frame")
            ctl.imu(sample)
            self.assertEqual(ctl.turn_imu_window(end), ())
