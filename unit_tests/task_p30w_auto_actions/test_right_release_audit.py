"""Regrade a right v2 release from native quaternions independently of the recorded claim."""
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_sdk import load_vendor
from auto_turn_replay import verify_turn_angle


class RightReleaseAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name) / "imu.jsonl.gz"
        self.journal = Path(temp.name) / "commands.jsonl"
        self.start = 3_000_000_000
        self.release = self.start + 6_150_000_000
        self.end = self.release + 2_000_000_000
        self.schedule = dict(control_profile="settled_angle_v2", requested_turn_rate_rad_s=.18,
                             fast_yaw_rad_s=None, slow_yaw_rad_s=-.18, rate_hz=10,
                             calibration_run_uuids=["6fdb2dd9e8a149be8a7057980140ca39",
                                                    "908d6622e6774f398765d510f25eb062"])
        losses = (.8243405121269234, 2.07257764977669)
        low, high = 59 + max(losses), 61 + min(losses)
        claimed = 61.5
        evidence = dict(control_profile="settled_angle_v2", release_loss_min_deg=min(losses),
                        release_loss_max_deg=max(losses), release_window_basis="directional_progress_deg",
                        release_window_low_deg=low, release_window_high_deg=high,
                        release_progress_deg=claimed, release_window_status="in_window",
                        release_window_margin_deg=min(claimed-low, high-claimed),
                        release_poll_period_ms=10., release_sample_age_ms=0., release_decision_tick="fine_poll")
        self.result = dict(evidence, target_yaw_deg=-60, measured_yaw_deg=-60, error_deg=0,
                           target_tolerance_deg=1, first_imu_board_ns=self.start, last_imu_board_ns=self.end,
                           gyro_bias_rad_s=0., imu_settled=True, arbiter_zero_observed=True,
                           zero_request_yaw_deg=-claimed, release_board_ns=self.release,
                           first_post_zero_send_ns=self.release + 2, end_mono_ns=self.end, peak_yaw_deg=-claimed)
        self.events = [
            dict(event="turn_reference", host_mono_ns=self.start, board_ns=self.start,
                 yaw_rad=math.radians(-160), gyro_bias_rad_s=0.),
            dict(event="sent", host_mono_ns=self.start + 1, phase="move", stage="slow",
                 seq=4, x=0., y=0., yaw=-.18),
            dict(event="turn_imu", host_mono_ns=self.release, receive_mono_ns=self.release,
                 board_ns=self.release, stage="slow", measured_yaw_deg=-claimed,
                 yaw_rad=math.remainder(math.radians(-160-claimed), math.tau),
                 gyro_z_rad_s=math.radians(-claimed / 6.15)),
            dict(evidence, event="turn_release", host_mono_ns=self.release, board_ns=self.release,
                 receive_mono_ns=self.release, measured_yaw_deg=-claimed, release_threshold_deg=-(low+high)/2),
            dict(event="send_attempt", host_mono_ns=self.release+1, phase="post", stage="post",
                 seq=65, x=0., y=0., yaw=0.),
            dict(event="sent", host_mono_ns=self.release+3, phase="post", stage="post",
                 seq=65, x=0., y=0., yaw=0.),
        ]

    def native_imu(self, at_release):
        """Cross the ±π wrap before release, then reach the same stationary -60° endpoint."""
        load_vendor()
        from latentos.codec import ImuData

        with gzip.open(self.raw, "wt") as stream:
            for board in range(self.start, self.end + 1, 5_000_000):
                if board <= self.release:
                    relative = at_release * (board - self.start) / (self.release - self.start)
                    rate = at_release / ((self.release - self.start) / 1e9)
                else:
                    seconds = (board - self.release) / 1e9
                    relative = at_release + (-60 - at_release) * min(1., seconds)
                    rate = -60 - at_release if seconds < 1 else 0.
                yaw = math.radians(-160 + relative)
                message = ImuData()
                message.fill_codec_metadata(board)
                message.quaternion.w, message.quaternion.z = math.cos(yaw/2), math.sin(yaw/2)
                message.angular_velocity.z = math.radians(rate)
                stream.write(json.dumps([board, board, "latentos/imu", message.encode().hex()]) + "\n")

    def verify(self):
        self.journal.write_text("".join(json.dumps(e) + "\n" for e in self.events))
        return verify_turn_angle(self.raw, self.result, expected_target_deg=-60, journal_path=self.journal,
                                 expected_control_profile="settled_angle_v2", expected_schedule=self.schedule)

    def test_matching_wrapped_imu_recovers_signed_right_release(self):
        self.native_imu(-61.5)
        report = self.verify()
        self.assertEqual(report["status"], "verified", report)
        self.assertAlmostEqual(report["raw_release_yaw_deg"], -61.5, places=4)

    def test_matching_endpoints_and_claims_cannot_conceal_an_early_physical_release(self):
        self.native_imu(-58.5)
        report = self.verify()
        self.assertAlmostEqual(report["measured_yaw_deg"], -60, places=4)
        self.assertEqual(report["status"], "incomplete", report)
        self.assertIn("right_release_imu_mismatch", report["issues"])
        self.assertAlmostEqual(report["raw_release_yaw_deg"], -58.5, places=4)

    def test_matching_native_release_cannot_validate_a_positive_threshold(self):
        self.native_imu(-61.5)
        release = next(e for e in self.events if e["event"] == "turn_release")
        release["release_threshold_deg"] *= -1
        self.assertIn("right_release_imu_mismatch", self.verify()["issues"])

    def test_exact_upper_bound_is_a_missed_trigger_even_when_the_endpoint_passes(self):
        event = next(e for e in self.events if e["event"] == "turn_release")
        high = event["release_window_high_deg"]
        self.native_imu(-high)
        event["measured_yaw_deg"] = self.result["zero_request_yaw_deg"] = -high
        self.result["peak_yaw_deg"] = -high
        imu = next(e for e in self.events if e["event"] == "turn_imu")
        imu.update(measured_yaw_deg=-high, yaw_rad=math.remainder(math.radians(-160-high), math.tau),
                   gyro_z_rad_s=math.radians(-high / 6.15))
        for row in (self.result, event):
            row.update(release_progress_deg=high, release_window_margin_deg=0.,
                       release_window_status="missed_above_window")
        report = self.verify()
        self.assertEqual(report["status"], "verified", report)
        for row in (self.result, event):
            row["release_window_status"] = "in_window"
        self.assertIn("right_release_imu_mismatch", self.verify()["issues"])

    def test_duplicating_incorrect_loss_or_poll_metadata_does_not_make_it_valid(self):
        self.native_imu(-61.5)
        event = next(e for e in self.events if e["event"] == "turn_release")
        for key, wrong in (("release_loss_min_deg", .8784298), ("release_loss_max_deg", 1.8907692),
                           ("release_poll_period_ms", 100.)):
            with self.subTest(key=key):
                original = self.result[key]
                self.result[key] = event[key] = wrong
                self.assertEqual(self.verify()["status"], "incomplete")
                self.result[key] = event[key] = original

    def test_schedule_must_describe_one_negative_rate_with_positive_requested_magnitude(self):
        self.native_imu(-61.5)
        for key, wrong in (("requested_turn_rate_rad_s", -.18), ("slow_yaw_rad_s", .18),
                           ("fast_yaw_rad_s", -.18)):
            with self.subTest(key=key):
                original = self.schedule[key]
                self.schedule[key] = wrong
                self.assertEqual(self.verify()["status"], "incomplete")
                self.schedule[key] = original

    def test_nonzero_attempt_after_release_invalidates_even_without_another_successful_send(self):
        self.native_imu(-61.5)
        self.events.append(dict(event="send_attempt", host_mono_ns=self.release + 100_000_000,
                                phase="move", stage="slow", seq=66, x=0., y=0., yaw=-.18))
        self.assertIn("unverified_settled_angle_release", self.verify()["issues"])

    def test_release_cannot_be_based_on_a_future_imu_callback(self):
        self.native_imu(-61.5)
        for event in self.events:
            if event["event"] in ("turn_imu", "turn_release"):
                event["receive_mono_ns"] += 1_000_000_000
        self.assertIn("unverified_settled_angle_release", self.verify()["issues"])

    def test_declared_zero_sample_age_cannot_hide_a_callback_one_second_before_the_sdk_tick(self):
        self.native_imu(-61.5)
        for event in self.events:
            if event["event"] in ("turn_imu", "turn_release"):
                event["receive_mono_ns"] -= 1_000_000_000
        self.assertIn("unverified_settled_angle_release", self.verify()["issues"])

    def test_zero_sent_eight_hundred_milliseconds_after_the_decision_is_too_late(self):
        self.native_imu(-61.5)
        for event in self.events:
            if event.get("phase") == "post":
                event["host_mono_ns"] += 800_000_000
        self.result["first_post_zero_send_ns"] += 800_000_000
        self.assertIn("unverified_settled_angle_release", self.verify()["issues"])
