"""Independent fixed-window measurement from closed native IMU and selected-command shards."""

import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_sdk import load_vendor
from auto_action_turn import turn_name
import auto_turn_tail

MS = 1_000_000


class IndependentTail(unittest.TestCase):
    def setUp(self):
        load_vendor()
        from latentos.codec import ImuData, Se2VelocityCommandData
        self.classes = ImuData, Se2VelocityCommandData
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trial = self.root / "自动补录" / "原地右转5度_001"
        self.trial.mkdir(parents=True)
        (self.root / "raw").mkdir()
        (self.root / "events.jsonl").touch()
        self.start = 1_000_000_000
        self.end = self.start + 1800 * MS
        self.board_offset = 30_000_000_000
        self.base = dict(capture_id="capture", boot_id="boot", device="P30W-C0-HW0D3",
                         source_kind="real", transport="pinned_ssh")
        self.meta = dict(name=self.trial.name, action=turn_name(-5), capture_id="capture",
                         boot_id="boot", device=self.base["device"], source=".", source_capture_id="capture",
                         run_uuid="run", start_ns=self.start, end_ns=self.end,
                         target={"relative_yaw_deg": -5}, execution_status="aborted",
                         result={"first_imu_board_ns": self.board(100), "gyro_bias_rad_s": 0.})
        self.events = []
        for t, s, phase, yaw in [(100, 1, "move", -.1), (1100, 2, "post", 0.)]:
            self.events.extend(dict(event=kind, seq=s, phase=phase, x=0, y=0, yaw=yaw,
                                    host_mono_ns=self.host(t) + j + 1)
                               for j, kind in enumerate(("send_attempt", "sent")))
        self.events.insert(0, dict(event="turn_reference", host_mono_ns=self.host(100),
                                   board_ns=self.board(100), yaw_rad=math.radians(-179), gyro_bias_rad_s=0.))
        self.events.insert(3, dict(event="turn_imu", stage="slow", receive_mono_ns=self.host(1100),
                                   host_mono_ns=self.host(1100), board_ns=self.board(1100),
                                   yaw_rad=math.remainder(math.radians(-184), math.tau), gyro_z_rad_s=-.08))
        self.markers = [dict(event=kind, name=self.meta["name"], run_uuid="run", host_mono_ns=t)
                        for kind,t in (("start", self.start), ("end", self.end))]
        self.write_json()

    def host(self, ms):
        return self.start + ms * MS

    def board(self, ms):
        return self.host(ms) + self.board_offset

    def write_json(self):
        (self.root / "session.json").write_text(json.dumps(self.base))
        (self.trial / "trial.json").write_text(json.dumps(self.meta))
        for path,rows in ((self.root / "markers.jsonl", self.markers),
                          (self.trial / "commands.jsonl", self.events)):
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def write_shard(self, *, skip_imu=(), nonzero=None, motionless=False, late_gyro=False,
                    until_ms=6950, skip_command=(), arb_board_offset_ms=0, after_stop=None):
        path = self.root / "raw/000001.jsonl.gz"
        with gzip.open(path, "wt") as out:
            for t in range(0, until_ms + 1, 5):
                host, board = self.host(t), self.board(t)
                def write(topic, packet):
                    out.write(json.dumps([host, host, topic, packet.encode().hex()]) + "\n")
                if t not in skip_imu:
                    imu = self.classes[0]()
                    imu.fill_codec_metadata(board)
                    if t <= 1100:
                        angle = -5 * max(0, (t-100)/1000)
                    elif after_stop is not None:
                        angle = after_stop(t)
                    else:
                        angle = -5 + .7 * min((t-1100)/400, 1)
                    yaw = math.radians(-179 + angle)
                    imu.quaternion.z, imu.quaternion.w = math.sin(yaw/2), math.cos(yaw/2)
                    imu.angular_velocity.z = -.08 if 100 < t <= 1100 else 0.
                    if late_gyro and t == 6695:
                        imu.angular_velocity.z = .07
                    write("latentos/imu", imu)
                if t % 20 == 0 and t not in skip_command:
                    arb = self.classes[1]()
                    arb.fill_codec_metadata(board + arb_board_offset_ms * MS)
                    arb.yaw = -.1 if 120 <= t <= 1100 and not motionless else 0.
                    if t == nonzero:
                        arb.x = .1
                    write("latentos/mc/se2_velocity_command", arb)

    def measure(self):
        return auto_turn_tail.measure_settled_tail(self.trial, self.meta, -5)

    def test_aborted_signed_turn_crosses_heading_wrap_and_measures_real_tail(self):
        self.write_shard()
        r = self.measure()
        self.assertEqual(r["status"], "observed", r)
        self.assertAlmostEqual(r["measured_yaw_deg"], -4.3, places=6)
        self.assertAlmostEqual(r["error_deg"], .7)
        self.assertEqual(r["zero_echo_board_ns"], self.board(1120))
        self.assertAlmostEqual(r["sdk_decision"]["yaw_deg"], -5)
        self.assertAlmostEqual(r["sdk_decision"]["settled_minus_release_deg"], .7)
        self.assertEqual(r["window"]["end_board_ns"], self.board(6800))
        self.assertEqual(r["window"]["samples"], 101)

    def test_intervening_nonzero_selected_command_invalidates_even_quiet_tail(self):
        self.write_shard(nonzero=4000)
        self.assertEqual(self.measure()["reason"], "subsequent_nonzero_arbiter")

    def test_quiet_median_can_hide_departure_at_end_of_window(self):
        self.meta["result"].update(last_imu_board_ns=self.board(1700), measured_yaw_deg=-5.)
        self.write_shard(after_stop=lambda t: -5 - max(0, min(.8, (t-2000)/2000))
                         - max(0, t-6300) * .0006)
        r = self.measure()
        self.assertEqual(r["status"], "observed")
        self.assertAlmostEqual(r["measured_yaw_deg"], -5.95, places=4)
        self.assertIs(r["window"].get("within_tolerance"), False)
        self.assertAlmostEqual(r["window"]["min_yaw_deg"], -6.1, places=4)
        self.assertAlmostEqual(r["window"]["max_yaw_deg"], -5.8, places=4)
        self.assertEqual(r["hold"]["first_outside_board_ns"], self.board(6635))
        self.assertAlmostEqual(r["hold"]["max_abs_error_deg"], 1.1, places=4)
        self.assertAlmostEqual(r["hold"]["tail_minus_endpoint_deg"], -.95, places=4)

    def test_brief_excursion_between_good_online_and_late_windows(self):
        self.meta["result"].update(last_imu_board_ns=self.board(1700), measured_yaw_deg=-5.)
        self.write_shard(after_stop=lambda t: -5 + max(0, 1.1 - abs(t-4000)/1000))
        r = self.measure()
        self.assertIs(r["window"].get("within_tolerance"), True)
        self.assertIs(r["hold"]["within_tolerance"], False)
        self.assertEqual(r["hold"]["first_outside_board_ns"], self.board(3905))
        self.assertAlmostEqual(r["hold"]["max_abs_drift_deg"], 1.1, places=4)
        self.assertAlmostEqual(r["hold"]["tail_minus_endpoint_deg"], 0., places=4)

    def test_hold_requires_the_same_controller_sample_and_angle(self):
        self.write_shard(after_stop=lambda t: -5.)
        for stamp, angle in ((self.board(1701), -5.), (self.board(1700), -5.1)):
            with self.subTest(stamp=stamp):
                self.meta["result"].update(last_imu_board_ns=stamp, measured_yaw_deg=angle)
                r = self.measure()
                self.assertEqual(r["status"], "observed")
                self.assertIsNone(r.get("hold"))
        self.meta["result"].update(last_imu_board_ns=self.board(1700), measured_yaw_deg=-5.)
        r = self.measure()
        self.assertIsNotNone(r.get("hold"))
        self.assertIs(r["hold"]["within_tolerance"], True)
        self.assertIsNone(r["hold"]["first_outside_board_ns"])

    def test_checkpoints_use_sdk_decision_board_time_not_the_later_echo(self):
        self.write_shard(after_stop=lambda t: -5 + min(t-1100, 3500) / 10000.)
        r = self.measure()
        self.assertEqual(r["status"], "observed")
        self.assertIn("checkpoints", r["sdk_decision"])
        a, b = r["sdk_decision"]["checkpoints"]
        self.assertEqual((a["board_ns"], b["board_ns"]), (self.board(2100), self.board(4100)))
        self.assertAlmostEqual(a["yaw_deg"], -4.9, places=4)
        self.assertAlmostEqual(b["yaw_deg"], -4.7, places=4)
        self.assertAlmostEqual(a["max_abs_delta_to_tail_from_here_deg"], .25, places=4)
        self.assertAlmostEqual(b["max_abs_delta_to_tail_from_here_deg"], .05, places=4)
        # A fault can request zero well after the controller's last IMU observation.
        sample = next(e for e in self.events if e["event"] == "turn_imu")
        sample.update(host_mono_ns=self.host(1000), receive_mono_ns=self.host(1000),
                      board_ns=self.board(1000), yaw_rad=math.remainder(math.radians(-183.5), math.tau))
        self.write_json()
        self.assertIsNone(self.measure()["sdk_decision"])

    def test_last_window_checks_every_gyro_sample_and_does_not_search_for_better_time(self):
        self.write_shard(late_gyro=True)
        self.assertEqual(self.measure()["reason"], "tail_imu_not_still")

    def test_unavailable_for_truncated_tail_gaps_before_tail_or_unconfirmed_motion(self):
        for kwargs,reason in ((dict(until_ms=6600), "missing_imu_window"),
                              (dict(skip_imu=range(4000,4050,5)), "imu_clock_discontinuity"),
                              (dict(skip_command=range(3800,4000,20)), "arbiter_clock_discontinuity"),
                              (dict(motionless=True), "missing_move_to_zero_echo")):
            with self.subTest(reason=reason):
                self.write_shard(**kwargs)
                self.assertEqual(self.measure()["reason"], reason)

    def test_new_action_marker_or_wrong_capture_cannot_own_the_tail(self):
        self.write_shard()
        self.markers.append(dict(event="start", name="other", host_mono_ns=self.host(2000)))
        self.write_json()
        self.assertEqual(self.measure()["reason"], "overlapping_action_marker")
        self.base["boot_id"] = "new"
        self.write_json()
        self.assertEqual(self.measure()["reason"], "capture_identity_mismatch")

    def test_cannot_follow_source_path_outside_session(self):
        self.meta["source"] = "../external"
        self.write_json()
        self.assertEqual(self.measure()["reason"], "capture_identity_mismatch")

    def test_board_zero_received_after_send_but_emitted_before_decision_is_rejected(self):
        self.write_shard(arb_board_offset_ms=-40)
        self.assertEqual(self.measure()["reason"], "zero_before_control_imu")

    def test_clock_alignment_or_reported_loss_prevents_observed_endpoint(self):
        self.write_shard(arb_board_offset_ms=250)
        self.assertEqual(self.measure()["reason"], "zero_clock_alignment")
        self.write_shard()
        fault = dict(event="queue_loss", topic="latentos/imu", host_mono_ns=self.host(5001),
                     first_mono_ns=self.host(5000), last_mono_ns=self.host(5001))
        (self.root / "events.jsonl").write_text(json.dumps(fault)+"\n")
        self.assertEqual(self.measure()["reason"], "capture_discontinuity")

    def test_002_raw_shards_match_independent_archived_tail(self):
        trial = (Path.home() / "Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z"
                 / "自动补录/原地左转60度_002")
        if not trial.is_dir():
            self.skipTest("Local real trial unavailable")
        result = auto_turn_tail.measure_settled_tail(trial, json.loads((trial/"trial.json").read_text()), 60)
        self.assertEqual(result["status"], "observed", result)
        self.assertAlmostEqual(result["measured_yaw_deg"], 58.457515, places=4)
        self.assertAlmostEqual(result["release_yaw_deg"], 60.437214, places=5)
        self.assertAlmostEqual(result["peak_yaw_deg"], 61.142080, places=5)
        self.assertAlmostEqual(result["sdk_decision"]["settled_minus_release_deg"], -1.890769, places=5)
