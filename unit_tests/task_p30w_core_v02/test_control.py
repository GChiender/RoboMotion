"""Acceptance against the exact development commands, pre-integration samples."""

import unittest
import numpy as np
from functools import lru_cache
from pathlib import Path
from core_v01.__main__ import experiment
from core_v01.world import World
from core_v02.controller import Controller

prior = Path(__file__).resolve().parents[1] / "task_p30w_core_v01"


@lru_cache
def run(case):
    steps, initial = experiment(case)
    w = World(controller=Controller())
    w.reset(**initial)
    obs = []
    for _, mode, cmd in steps:
        obs.append(np.r_[w.data.qpos[:7], w.data.qvel[3:6]])
        w.step(cmd, mode)
    return np.asarray(obs), w.saturation


class Turning(unittest.TestCase):
    def test_no_rear_hip_clipping(self):
        _, counts = run("D04-D05")
        self.assertEqual(counts[2:4].tolist(), [0, 0])

    def test_both_directions_smoother(self):
        x, _ = run("D04-D05")
        with np.load(prior / "real/v01/first.npz") as a:
            for lo, hi in a["edges_ns"]:
                keep = (a["board_ns"] >= lo + 10**9) & (a["board_ns"] < hi - 10**9)
                old = a["observed_sim"][keep, 9]
                rate = x[keep, 9]
                with self.subTest(start=int(lo)):
                    self.assertLess(rate.std(), old.std())
                    truth = a["imu"][keep, 5]
                    self.assertLess(
                        np.linalg.norm(truth - rate), np.linalg.norm(truth - old)
                    )


class Lateral(unittest.TestCase):
    def test_reduce_fore_aft_both_sides(self):
        for case in ("left", "right"):
            x, _ = run(case)
            with (
                self.subTest(direction=case),
                np.load(prior / f"flat_release/{case}.npz") as a,
            ):
                start = 65
                u, v = np.cos(a["yaw"][start]), np.sin(a["yaw"][start])
                dx, dy = x[-1, :2] - x[start, :2]
                old_x, old_y = a["base"][-1, :2] - a["base"][start, :2]
                self.assertLess(abs(dx * u + dy * v), abs(old_x * u + old_y * v))
                self.assertGreater((dy * u - dx * v) * (1 if case == "left" else -1), 0)


class CaptureStart(unittest.TestCase):
    def test_initial_pose_transfer(self):
        from core_v01.real import observed_initial

        for i in range(1, 9):
            with (
                np.load(prior / f"translate/v01/B{i:02}.npz") as a,
                self.subTest(segment=i),
            ):
                w = World(controller=Controller())
                w.reset(**observed_initial(a))
                for v in a["u"][:10]:
                    w.step(v)
                self.assertEqual(w.saturation.sum(), 0, w.saturation)


class ResetAndMotion(unittest.TestCase):
    def test_reset_stands_and_clears_history(self):
        from core_v01.controller import Q_STAND

        w = World(controller=Controller())
        for _ in range(120):
            w.step((0.0, 0.0, 1.3))
        self.assertTrue(np.any(w.controller.ripple))
        self.assertTrue(np.all(abs(w.controller.ripple) <= 0.09 + 1e-15))
        w.reset()
        self.assertFalse(np.any(w.controller.ripple))
        self.assertEqual((w.controller.spin, w.controller.turn_share), (0.0, 0.0))
        actual = w.step((0.0, 0.0, 0.0), mode="stand")
        np.testing.assert_array_equal(actual[:12, 0], Q_STAND[:12])
        np.testing.assert_array_equal(
            actual, World().step((0.0, 0.0, 0.0), mode="stand")
        )

    def test_same_limits_mixed_turn_then_stop(self):
        w = World(controller=Controller())
        for cmd, n in [
            ((0.4, 0.1, 0.36), 100),
            ((0.0, -0.1, -0.36), 100),
            ((0.0, 0.0, 0.0), 100),
        ]:
            for _ in range(n):
                signal = w.step(cmd)
                self.assertTrue(np.all(np.isfinite(signal)))
                np.testing.assert_array_equal(
                    signal[:, 5], np.repeat([110.0, 60.0], [12, 4])
                )
                self.assertLessEqual(np.max(abs(signal[12:, 1])), 15.0)
        self.assertFalse(np.any(w.controller.ripple))
        self.assertLess(np.linalg.norm(w.data.qvel[:3]), 0.03)
        self.assertLess(np.linalg.norm(w.data.qvel[3:6]), 0.06)

    def test_second_turn_pair_against_archive(self):
        z, counts = run("D06-D07")
        with np.load(prior / "real/v01/second.npz") as a:
            truth = a["imu"][:, 5]
            self.assertEqual(counts.sum(), 0)
            self.assertLess(
                np.linalg.norm(z[:, 9] - truth),
                np.linalg.norm(a["observed_sim"][:, 9] - truth),
            )
            for lo, hi in a["edges_ns"]:
                keep = (a["board_ns"] >= lo + 10**9) & (a["board_ns"] < hi - 10**9)
                self.assertGreater(z[keep, 9].mean() * truth[keep].mean(), 0)
                self.assertLess(z[keep, 9].std(), a["observed_sim"][keep, 9].std())

    def test_render_only_and_invalid(self):
        from core_v01.__main__ import simulate
        from core_v01.viewer import Display

        steps = experiment("arc-left")[0][65:73]
        with Display(visible=False) as view:
            a = simulate(steps, {}, view, controller=Controller())
        b = simulate(steps, {}, controller=Controller())
        for k in ("base", "mit", "saturation"):
            np.testing.assert_array_equal(a[k], b[k])
        for request in [
            (0.0, 0.0, np.nan),
            (1.01, 0.0, 0.0),
            (0.0, 0.31, 0.0),
            (0.0, 0.0, 1.4),
        ]:
            with self.assertRaises(ValueError):
                World(controller=Controller()).step(request)
