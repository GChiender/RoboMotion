"""Offline feedback-loop tests. The plant wraps yaw at ±π and has angular inertia."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from test_drive import Clock, ZERO


class TurnPlant:
    def __init__(self, clock, attitude_deg=160.0, gain=0.9):
        self.clock = clock
        self.yaw = math.radians(attitude_deg)
        self.rate = 0.0
        self.gain = gain
        self.target = ZERO
        self.last = clock.t
        self.commands = []
        self.imu_transform = lambda row: row
        self.arbiter_transform = lambda values: values

    def send(self, *target):
        self.commands.append((self.clock.t, target))
        self.target = target

    def latest(self):
        return self.clock.t - 1, *self.arbiter_transform(self.target)

    def latest_imu(self):
        dt = (self.clock.t - self.last) / 1e9
        self.last = self.clock.t
        old = self.rate
        self.rate += (self.gain * self.target[2] - self.rate) * (1.0 - math.exp(-dt / 0.12))
        self.yaw += (old + self.rate) * dt / 2
        wrapped = math.remainder(self.yaw, 2 * math.pi)
        return self.imu_transform(
            (self.clock.t - 10, self.clock.t + 98_500, wrapped, self.rate + 0.006)
        )


class TurnControl(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.plant = TurnPlant(self.clock)
        self.events = []

    def run_turn(self, health=lambda: None, log=None):
        self.assertIsNotNone(importlib.util.find_spec("auto_action_turn"), "缺少原地左转闭环入口")
        from auto_action_turn import execute_turn

        return execute_turn(
            "原地左转90度",
            self.plant,
            health,
            self.events.append if log is None else log,
            clock=self.clock,
        )

    def test_relative_left_turn_across_wrap_then_settles(self):
        result = self.run_turn()
        self.assertAlmostEqual(result["measured_yaw_deg"], math.degrees(self.plant.yaw) - 160)
        self.assertLessEqual(abs(result["error_deg"]), 3)
        self.assertTrue(result["imu_settled"] and result["arbiter_zero_observed"])
        self.assertFalse(result["physical_stop_verified"])
        sent = [r for r in self.events if r["event"] == "sent"]
        self.assertEqual([r["seq"] for r in sent], list(range(1, len(sent) + 1)))
        active = [r for r in sent if r["phase"] == "move"]
        self.assertTrue(all(r["x"] == r["y"] == 0 for r in sent))
        self.assertEqual(list(dict.fromkeys(r["yaw"] for r in active)), [0.25, 0.13])
        self.assertGreaterEqual(active[0]["host_mono_ns"] - sent[0]["host_mono_ns"], 1_000_000_000)
        self.assertGreaterEqual(sent[-1]["host_mono_ns"] - active[-1]["host_mono_ns"], 600_000_000)
        self.assertEqual(sent[-1]["yaw"], 0.0)

    def test_endpoints_name_the_two_raw_samples_used_for_the_heading(self):
        result = self.run_turn()
        reference = next(r for r in self.events if r["event"] == "turn_reference")
        last = [r for r in self.events if r["event"] == "turn_imu"][-1]
        self.assertEqual(
            (result["first_imu_board_ns"], result["last_imu_board_ns"]),
            (reference["board_ns"], last["board_ns"]),
        )
        raw_angle = math.degrees(math.remainder(last["yaw_rad"] - reference["yaw_rad"], 2 * math.pi))
        self.assertAlmostEqual(result["measured_yaw_deg"], raw_angle)

    def test_overall_deadline_caps_slow_progress(self):
        self.plant.gain = 0.23
        with self.assertRaisesRegex(RuntimeError, "超时"):
            self.run_turn()
        self.assertLessEqual(self.clock.t, 119_000_000_000)
        self.assertEqual(self.plant.commands[-1][1], ZERO)

    def test_no_motion_noisy_baseline_or_stale_at_start(self):
        for fault in ("none", "stale", "moving", "drifting"):
            with self.subTest(fault=fault):
                self.setUp()

                def transform(row):
                    host, board, yaw, gyro = row
                    if fault == "none":
                        return None
                    if fault == "stale":
                        return host - 500_000_000, board, yaw, gyro
                    if fault == "moving":
                        return host, board, yaw, gyro + 0.25
                    return host, board, yaw + (board - 100_000_000_000) * 0.12e-9, gyro

                self.plant.imu_transform = transform
                with self.assertRaises(RuntimeError):
                    self.run_turn()
                self.assertTrue(self.plant.commands)
                self.assertTrue(all(v == ZERO for _, v in self.plant.commands))

    def test_stall_and_wrong_direction_abort_with_final_angle(self):
        for gain in (0, -0.6):
            with self.subTest(gain=gain):
                self.setUp()
                self.plant.gain = gain
                with self.assertRaises(RuntimeError):
                    self.run_turn()
                self.assertLess(self.clock.t, 105_000_000_000)
                self.assertTrue(any(v != ZERO for _, v in self.plant.commands))
                self.assertEqual(self.plant.commands[-1][1], ZERO)
                failed = next(r for r in self.events if r["event"] == "turn_incomplete")
                self.assertIsNotNone(failed["measured_yaw_deg"])
                self.assertFalse(failed["imu_settled"])

    def test_yaw_jump_or_imu_loss_while_turning_stops_promptly(self):
        for fault in ("jump", "old_board", "drop", "frozen_yaw", "gyro_disagrees"):
            with self.subTest(fault=fault):
                self.setUp()

                def transform(row):
                    if self.plant.target == ZERO:
                        return row
                    host, board, yaw, gyro = row
                    if fault == "jump":
                        return host, board, yaw + 1.5, gyro
                    if fault == "old_board":
                        return host, 100_000_000_000, yaw, gyro
                    if fault == "drop":
                        return None
                    if fault == "gyro_disagrees":
                        return host, board, yaw, 0.0
                    return host, board, math.radians(160), gyro

                self.plant.imu_transform = transform
                with self.assertRaises(RuntimeError):
                    self.run_turn()
                self.assertLess(self.clock.t, 105_000_000_000)
                self.assertEqual(self.plant.commands[-1][1], ZERO)

    def test_overshoot_or_recoil_outside_tolerance_cannot_finish(self):
        for recoil in (1, -1):
            with self.subTest(direction=recoil):
                self.setUp()

                def transform(row):
                    host, board, yaw, gyro = row
                    if self.plant.target == ZERO and any(v != ZERO for _, v in self.plant.commands):
                        self.plant.yaw += 0.052 * recoil
                        yaw += 0.052 * recoil
                        gyro = 0.52 * recoil
                    return host, board, math.remainder(yaw, 2 * math.pi), gyro

                self.plant.imu_transform = transform
                with self.assertRaises(RuntimeError):
                    self.run_turn()
                self.assertEqual(self.plant.commands[-1][1], ZERO)
                first_zero = next(
                    i
                    for i in range(1, len(self.plant.commands))
                    if self.plant.commands[i - 1][1] != ZERO and self.plant.commands[i][1] == ZERO
                )
                self.assertTrue(all(v == ZERO for _, v in self.plant.commands[first_zero:]))

    def test_missing_or_overridden_arbiter_and_interruption_send_zero(self):
        for fault in ("missing", "override", "health", "interrupt"):
            with self.subTest(fault=fault):
                self.setUp()
                if fault == "missing":
                    self.plant.arbiter_transform = lambda target: ZERO
                if fault == "override":
                    self.plant.arbiter_transform = (
                        lambda target: (0.1, 0.0, 0.0) if target != ZERO else ZERO
                    )

                def health():
                    if self.plant.target != ZERO and fault in ("health", "interrupt"):
                        raise (KeyboardInterrupt if fault == "interrupt" else RuntimeError)("stop")

                with self.assertRaises((RuntimeError, KeyboardInterrupt)):
                    self.run_turn(health=health)
                self.assertEqual(self.plant.commands[-1][1], ZERO)

    def test_transient_arbiter_override_between_polls_aborts_even_if_latest_matches(self):
        for phase, transient in (
            ("fast", (0.15, 0.0, 0.0)),
            ("fast", (0.0, 0.0, -0.2)),
            ("post", (0.0, 0.0, 0.13)),
        ):
            with self.subTest(phase=phase, transient=transient):
                self.setUp()
                counts = {}

                def drain():
                    last = self.plant.latest()
                    v = self.plant.target
                    stage = (
                        "fast"
                        if v[2] == 0.25
                        else (
                            "post"
                            if not any(v) and 0.25 in [r[1][2] for r in self.plant.commands]
                            else "other"
                        )
                    )
                    counts[stage] = counts.get(stage, 0) + 1
                    if stage == phase and counts[stage] == 3:
                        bad = (self.clock.t - 30_000_000, *transient)
                        return ([bad, last], last)
                    return ([last], last)

                self.plant.turn_arbiter_samples = drain
                with self.assertRaisesRegex(RuntimeError, "仲裁"):
                    self.run_turn()
                self.assertEqual(self.plant.commands[-1][1], ZERO)

    def test_buffered_old_stage_and_inflight_previous_echo_are_accepted(self):
        previous = None

        def drain():
            nonlocal previous
            last = self.plant.latest()
            target = self.plant.target
            rows = []
            if previous is not None and previous != target:
                # Arrived just before send, then in flight after send, then new echo.
                changed = self.plant.commands[-1][0]
                rows.extend([(changed - 1, *previous), (changed + 10_000_000, *previous)])
            rows.append(last)
            previous = target
            return rows, last

        self.plant.turn_arbiter_samples = drain
        self.assertTrue(self.run_turn()["imu_settled"])

    def test_journal_failure_after_first_move_still_sends_zero(self):
        def log(row):
            if self.plant.target != ZERO:
                raise OSError("disk full")
            self.events.append(row)

        with self.assertRaises(OSError):
            self.run_turn(log=log)
        self.assertEqual(self.plant.commands[-1][1], ZERO)
