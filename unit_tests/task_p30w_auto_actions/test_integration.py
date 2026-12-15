"""Run an entire turn through the CLI with simulated devices and a virtual monotonic clock."""

from bisect import bisect_right
from contextlib import contextmanager, nullcontext
import gzip
import json
import math
import os
import sqlite3
import struct
import sys
import time
import unittest
from unittest.mock import patch
import test_runner
import test_data
from test_drive import Clock

sys.path.insert(0, str(test_runner.APP.parent))
import auto_action_sdk
import auto_action_drive
import auto_action_data
import auto_action_turn


class AutomaticCaptureIntegration(unittest.TestCase):
    def test_short_left_clean_and_reverse_at_last_frame(self):
        for conflict in (False, True):
            with self.subTest(conflict=conflict):
                self.exercise_preset("短时左横移",(0.,.52,0.),6,tail_conflict=conflict)

    def test_two_second_left_and_reverse_at_last_frame(self):
        for conflict in (False, True):
            with self.subTest(conflict=conflict):
                self.exercise_preset("下探左横移2秒",(0.,.52,0.),20,tail_conflict=conflict)

    def test_axis_with_cameras_and_rechecked_evidence(self):
        for action in ("慢速前进", "下探后退", "纯左横移", "对照右横移"):
            with self.subTest(action=action):
                self.exercise_preset(action,auto_action_drive.AXIS_ACTIONS[action],12)

    def test_axis_final_conflict_kept_incomplete(self):
        self.exercise_preset("纯左横移",(0.,.6,0.),12,tail_conflict=True)

    def test_right_turn_export_from_the_live_entry_point(self):
        self.exercise_preset("行进右转", (0.1, 0.0, -0.18), 20)

    def test_relative_turn_with_raw_imu_replay_and_both_cameras(self):
        self.exercise_preset(auto_action_turn.TURN_ACTION, None, None)

    def test_signed_sixty_calibration_through_cli_capture_and_export(self):
        for requested in (-60, 60):
            for rate in (.13, .18):
                with self.subTest(degrees=requested, rate=rate):
                    self.exercise_preset(auto_action_turn.turn_name(requested), None, None, turn_rate=rate)

    def test_single_tick_forward_and_reverse_export(self):
        for action, x in [("前进短脉冲", 0.1), ("后退短脉冲", -0.1)]:
            with self.subTest(action=action):
                self.exercise_preset(action, (x, 0.0, 0.0), 1)

    def test_v2_subcycle_zero_is_exported_with_native_imu_arbiter_and_both_videos(self):
        self.exercise_preset("原地左转60度", None, None, turn_rate=.18, settled_v2=True)

    def test_right_v2_signed_release_matches_the_native_imu_and_calibration(self):
        self.exercise_preset("原地右转60度", None, None, turn_rate=.18, settled_v2=True)

    def exercise_preset(self, action, target, ticks, *, turn_rate=None, settled_v2=False, tail_conflict=False):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        session = fixture.s
        app = fixture.mod
        clock = Clock()
        clock.t = fixture.mono
        origin = clock.t
        wall_offset = clock.time_ns() - clock.monotonic_ns()
        sent = []
        first_stop = None
        degrees = auto_action_turn.turn_degrees(action)
        turn = degrees is not None
        axis = action in auto_action_drive.AXIS_ACTIONS
        if turn:
            auto_action_sdk.load_vendor()
            from latentos.codec import ImuData

        def attitude(t):
            previous = origin
            angle = math.radians(155)
            rate = 0.0
            for stamp, values in sent:
                if stamp >= t:
                    break
                angle += (stamp - previous) * 1e-9 * rate
                previous, rate = stamp, 0.9 * values[2]
            angle += (t - previous) * 1e-9 * rate
            if settled_v2 and first_stop is not None and t > first_stop:
                brake_s = .4
                fraction = min((t - first_stop) * 1e-9 / brake_s, 1.)
                loss = math.copysign(math.radians(1.4), degrees)
                angle -= loss * (1 - math.cos(math.pi * fraction)) / 2
                rate -= loss * math.pi * math.sin(math.pi * fraction) / (2 * brake_s)
            return angle, rate

        def heartbeat():
            now = clock.t
            fixture.put(
                "capture.json",
                dict(
                    state="recording",
                    ready=True,
                    transport_up=True,
                    updated_mono_ns=now,
                    last_seen_mono_ns={k: now for k in (*app.CLIPS.TOPICS, app.SE2)},
                ),
            )
            fixture.put(
                "三路严格稳定监测/当前状态.json",
                dict(
                    session_id=fixture.cap,
                    window_s=61,
                    checked_unix_ns=clock.time_ns(),
                    ready_60s=True,
                    telemetry_fresh=True,
                    capture_alive=True,
                    last_faults=[],
                ),
            )
            fixture.put(
                "同步影像/时间对齐/实时核对.json",
                dict(
                    checked_host_unix_ns=clock.time_ns(),
                    cameras={c: {"counts": {"matched": 10}} for c in app.CAMERAS},
                ),
            )
            for cam in app.CAMERAS:
                fixture.put(
                    f"同步影像/{cam}/0000001.jsonl",
                    dict(host_rx_mono_ns=now, jpeg_markers=True, board_unix_ns=now),
                )

        @contextmanager
        def connect(_, *, with_imu=False, with_arbiter=False):
            self.assertEqual(with_imu, turn)
            self.assertEqual(with_arbiter,axis)

            class Controller:
                if axis:
                    def turn_arbiter_samples(self):
                        last = self.latest()
                        return [last], last

                def check_locomotion(self):
                    pass

                def send(self, *v):
                    nonlocal first_stop
                    if first_stop is None and sent and sent[-1][1][2] and v == (0., 0., 0.):
                        first_stop = clock.t
                    sent.append((clock.t, v))

                def imu(self, t):
                    angle, rate = attitude(t)
                    return t, t + wall_offset, math.remainder(angle, 2 * math.pi), rate

                def latest_imu(self):
                    t = origin + ((clock.t - origin) // 5_000_000 - 1) * 5_000_000
                    return self.imu(t)

                def turn_imu_window(self, end_board_ns):
                    t = end_board_ns - wall_offset
                    return [self.imu(h) for h in range(t - 500_000_000, t + 1, 5_000_000)]

                def latest(self):
                    heartbeat()
                    return (
                        (clock.t - 1, *sent[-1][1])
                        if sent
                        else (clock.t - 1, 0.0, 0.0, 0.0)
                    )

            yield Controller()

        real_export = auto_action_data.export_trial

        def fake_recorder_and_export(s, trial):
            # Persist the simulated instrument streams after the capture watermark crosses the interval.
            # Input to export_trial has the same format as field capture; export itself is unmodified.
            rows = []
            stamps = [t for t, _ in sent]
            duration_ms = (clock.t - origin) // 1_000_000
            for ms in range(-20, duration_ms + 101):
                h = origin + ms * 1_000_000
                b = h + wall_offset
                for k, (topic, period, size) in enumerate(
                    zip(app.CLIPS.TOPICS, (5, 2, 2), (132, 842, 1098))
                ):
                    if ms % period:
                        continue
                    buf = bytearray(size)
                    buf[:4] = b"LOCD"
                    buf[16] = 1
                    buf[17:25] = b.to_bytes(8, "little")
                    buf[25] = 16 if k else 1
                    if turn and k == 0:
                        angle, rate = attitude(h)
                        imu = ImuData()
                        imu.fill_codec_metadata(b)
                        imu.quaternion.z, imu.quaternion.w = (
                            math.sin(angle / 2),
                            math.cos(angle / 2),
                        )
                        imu.angular_velocity.z = rate
                        buf = imu.encode()
                    if axis and k and action != "对照右横移":
                        # Imported fixture uses a different origin and 250 Hz clock.
                        # Adapt both to this 500 Hz capture, keeping the vendor layout.
                        from test_axis_response import packet
                        walk = not action.startswith(("下探", "短时")) and 2330 <= ms < 2000 + ticks*100
                        buf = bytearray.fromhex(packet(topic, ms - 2000, walk, None))
                        struct.pack_into("<q", buf, 17, b)
                        if k == 2:
                            struct.pack_into("<16h", buf, len(buf)-32, *([ms//2 % 200]*16))
                    rows.append([b, h, topic, buf.hex()])
                if ms % 20 == 0:
                    i = bisect_right(stamps, h) - 1
                    v = sent[i][1] if i >= 0 else (0.0, 0.0, 0.0)
                    if tail_conflict and ms == duration_ms - 20:
                        v = (-.1,0.,0.)
                    data = test_data.FRAME.pack(
                        b"LOCD", 1, 0, 0, 0xA5A0714C5AD2F368, 1, b, *v
                    )
                    rows.append([b, h, app.SE2, data.hex()])
            (s / "raw").mkdir()
            with gzip.open(s / "raw/000001.jsonl.gz", "wt") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            (s / "events.jsonl").touch()
            with sqlite3.connect(s / "同步影像/时间对齐/逐帧IMU.sqlite3") as conn:
                conn.execute(
                    "create table frame_imu_board(camera,mjpg_file,offset_bytes,length_bytes,sequence,"
                    "camera_epoch,host_rx_mono_ns,board_unix_ns,board_match_status,metadata_json,v4l2_flags)"
                )
                for cam in app.CAMERAS:
                    folder = s / "同步影像" / cam
                    (folder / "events.jsonl").touch()
                    with (folder / "0000001.mjpg").open("wb") as output:
                        for seq in range(duration_ms // 100 + 2):
                            h = origin + seq * 100_000_000
                            data = b"\xff\xd8" + bytes([seq]) + b"\xff\xd9"
                            offset = output.tell()
                            output.write(data)
                            conn.execute(
                                "insert into frame_imu_board values(?,?,?,?,?,?,?,?,?,?,?)",
                                (
                                    cam,
                                    f"{cam}/0000001.mjpg",
                                    offset,
                                    len(data),
                                    seq,
                                    1,
                                    h,
                                    h + wall_offset,
                                    "matched",
                                    "{}",
                                    0,
                                ),
                            )
            return real_export(s, trial)

        original_drive = (
            auto_action_turn.execute_turn if turn else auto_action_drive.execute
        )

        def simulated_clock_drive(action, ctrl, health, log, **options):
            return original_drive(action, ctrl, health, log, clock=clock, **options)

        heartbeat()
        with (
            patch.object(time, "monotonic_ns", clock.monotonic_ns),
            patch.object(time, "time_ns", clock.time_ns),
            patch.object(auto_action_sdk, "open_controller", connect),
            patch.object(app, "execute_motion", simulated_clock_drive),
            patch.object(app, "confirm_axis_site", return_value=3.0),
            patch("auto_velocity_owner.temporary_sdk_velocity", return_value=nullcontext(lambda: None)) as lease,
            patch.object(auto_action_turn, "execute_turn", simulated_clock_drive),
            patch.object(auto_action_data, "export_trial", fake_recorder_and_export),
            patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(session)}),
            patch("signal.signal"),
        ):
            command = ["--run", action] if turn_rate is None else ["--turn-deg", str(degrees), "--turn-rate", str(turn_rate)]
            if settled_v2:
                command.extend(["--settled-angle", "v2"])
            rc = app.main(["--session", str(session), *command])
        if axis:
            lease.assert_called_once_with(session,allow_release=False,require_locomotion=True)
        self.assertEqual(rc, 2 if tail_conflict else 0)
        trial = session / "自动补录" / f"{action}_001"
        meta = json.loads((trial / "trial.json").read_text())
        if turn:
            report = json.loads((trial / "data/export.json").read_text())
            self.assertEqual(report["status"], "exported", report)
            replay = report["turn_angle"]
            self.assertEqual(replay["status"], "verified")
            self.assertEqual(replay["gyro_bias_source"], "controller_baseline")
            self.assertGreaterEqual(replay["settling_sample_count"], 99)
            self.assertLessEqual(replay["settling_peak_abs_gyro_rad_s"], replay["settling_gyro_limit_rad_s"])
            self.assertEqual(real_export(session, trial)["turn_angle"], replay)
            tolerance = 3.0 if degrees == 90 else 1.0
            self.assertLessEqual(abs(report["turn_angle"]["measured_yaw_deg"] - degrees), tolerance)
            expected_rates = [0.25, 0.13] if turn_rate is None else [math.copysign(turn_rate, degrees)]
            self.assertEqual(report["turn_schedule_rates_rad_s"], expected_rates)
            self.assertEqual([s["target"][2] for s in report["move_evidence"]["stages"]], expected_rates)
            self.assertTrue(
                all(stage["matched"] for stage in report["move_evidence"]["stages"])
            )
            if settled_v2:
                self.assertEqual(meta["schedule"]["control_profile"], "settled_angle_v2")
                self.assertEqual(meta["result"]["control_profile"], "settled_angle_v2")
                self.assertGreaterEqual(replay["zero_dwell_s"], 1.)
                self.assertTrue(report["move_evidence"]["final_zero"]["verified"])
                moving_sends = [t for t, target in sent if target[2]]
                self.assertTrue(all(b-a == 100_000_000 for a, b in zip(moving_sends, moving_sends[1:])))
                self.assertGreater(first_stop - moving_sends[-1], 0)
                self.assertLess(first_stop - moving_sends[-1], 100_000_000)
                if degrees < 0:
                    self.assertAlmostEqual(replay["raw_release_yaw_deg"], meta["result"]["zero_request_yaw_deg"], places=4)
                    self.assertLess(replay["raw_release_yaw_deg"], -61.44)
                    meta["schedule"]["calibration_run_uuids"] = ["8e80c0b55ddf45b3882288c8300b70e1",
                                                                 "6da1c734e39a480b8968cc161fac42ce"]
                    (trial / "trial.json").write_text(json.dumps(meta))
                    wrong_direction = real_export(session, trial)
                    self.assertEqual(wrong_direction["status"], "incomplete")
                    self.assertIn("invalid_settled_angle_calibration", wrong_direction["turn_angle"]["issues"])
            man = json.loads((trial / "data/manifest.json").read_text())
            self.assertGreater(min(man["frame_counts"].values()), 60)
            return
        self.assertEqual(meta["schedule"]["move_s"], ticks / 10)
        self.assertEqual(meta["target"], dict(zip(("x", "y", "yaw"), target)))
        report = json.loads((trial / "data/export.json").read_text())
        if action in ("短时左横移","下探左横移2秒"):
            from auto_axis_summary import summarize
            summary = summarize(session)
            stats = summary["trials"][0]["longitudinal_x"]
            self.assertEqual(stats["sent"], dict(samples=40+ticks,forward=0,reverse=0))
            self.assertEqual(stats["observer"],dict(samples=41+ticks,forward=0,reverse=0))
            self.assertEqual(stats["readback"],dict(samples=5*(40+ticks),forward=0,reverse=int(tail_conflict)))
            self.assertIsNone(summary["observed"]["左横移"]["highest_stand"])
        if tail_conflict:
            from auto_axis_summary import summarize
            self.assertEqual(summarize(session)["trials"][0]["status"],"incomplete")
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["axis_check"]["cross_axis_count"], 1)
            self.assertIn("axis_cross_on_readback", report["move_evidence"]["issues"])
            self.assertTrue((trial / "data/raw.jsonl.gz").is_file())
            return
        self.assertEqual(report["status"], "exported",report["move_evidence"])
        edge = 20 if axis else 10
        self.assertEqual(report["sent"]["nonzero_sent"], ticks)
        self.assertEqual(report["sent"]["sent"], 2*edge + ticks)
        self.assertEqual(report["arbitrated"]["nonzero"], 5 * ticks)
        self.assertEqual(report["move_evidence"]["matched"], 5 * ticks)
        man = json.loads((trial / "data/manifest.json").read_text())
        self.assertEqual(
            man["frame_counts"], {"video0": 2*edge + ticks, "video2": 2*edge + ticks}
        )
        self.assertEqual(
            [v for _, v in sent], [(0, 0, 0)] * edge + [target] * ticks + [(0, 0, 0)] * edge
        )
        self.assertEqual(sent[edge + ticks][0] - sent[edge][0], ticks * 100_000_000)
        if axis:
            from auto_axis_summary import summarize
            row = summarize(session)["trials"][0]
            self.assertEqual(row["status"],"exported",row)
            if action == "对照右横移":
                self.assertEqual(row["response_status"],"unavailable")
                self.assertEqual(row["tail_100ms"],"unknown")
            else:
                self.assertEqual(row["response_status"],"available",row)
                stood = action.startswith(("下探","短时"))
                self.assertEqual(row["tail_100ms"],"stand" if stood else "walk")
                self.assertEqual(row["walk_delay_ms"], None if stood else 330.)
            check = report["axis_check"]
            self.assertEqual(check["matched"], 5 * ticks)
            self.assertEqual(check["cross_axis_count"],0)
            self.assertTrue(check["final_zero_observed"])
            self.assertFalse(check["physical_stop_verified"])
            self.assertEqual(check["max_abs"],dict(zip(("x","y","yaw"),map(abs,target))))
            self.assertEqual(meta["operator_reported_clearance_m"],3.)
            self.assertEqual(real_export(session,trial)["axis_check"], check)
            meta["target"]["yaw"] = 0.1
            (trial / "trial.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                real_export(session,trial)
            self.assertEqual(summarize(session)["trials"][0]["status"],"invalid")


if __name__ == "__main__":
    unittest.main()
