import unittest
import numpy as np
from solver_crossover import partition, delivery, Clocked, jobs, release_score


class ReferenceReplays(unittest.TestCase):
    def test_balanced_contrasts(self):
        d = partition(1.0, 3.0, -2.0, 4.0)
        self.assertEqual(
            [d[k] for k in ("delta", "physics", "command", "interaction")],
            [3.0, 4.0, -1.0, 4.0],
        )
        self.assertAlmostEqual(d["physics"] + d["command"], 3.0)
        self.assertAlmostEqual(partition(2.0, 0.0, 2.0, 0.0)["command"], 0.0)
        self.assertAlmostEqual(partition(-1.0, -1.0, 7.0, 7.0)["physics"], 0.0)
        for value in [np.inf, np.nan]:
            with self.assertRaises(ValueError):
                partition(value, 0.0, 1.0, 4.0)

    def test_conditions_and_tape_integrity(self):
        self.assertEqual(len(set(jobs())), 4800)
        u = np.zeros((72, 16, 6))
        u[:, :, 5] = 1.0
        v = Clocked(u)
        for t in range(len(u)):
            row = v.step(
                None, None, None, None, None, mode=("stand" if t < 65 else "walk")
            )
            np.testing.assert_array_equal(row, u[t])
        with self.assertRaises(ValueError):
            v.step(None, None, None, None, None, mode="walk")
        v.reset()
        with self.assertRaises(ValueError):
            v.step(None, None, None, None, None, mode="walk")
        with self.assertRaises(ValueError):
            Clocked(u[:, :15])
        u[0, 1, 4] = np.nan
        with self.assertRaises(ValueError):
            Clocked(u)

    def test_past_only_delivery(self):
        u = np.arange(4 * 16 * 6, dtype=float).reshape(4, 16, 6)
        initial = np.full((16, 6), -10.0)
        delays = np.array([0, 2, 20, 40] * 4)
        a = delivery(u, initial, delays)
        np.testing.assert_array_equal(a[0].reshape(40, 16, 6)[0, 1], initial[1])
        np.testing.assert_array_equal(a[0, 2, 1], u[0, 1])
        np.testing.assert_array_equal(a[2, 39, 3], u[1, 3])
        for k in (-1, 41):
            with self.assertRaises(ValueError):
                delivery(u, initial, np.full(16, k))

    def test_terminal_measurements_exclude_the_last_released_pose(self):
        b = np.zeros((3740, 10))
        b[:, 6] = 1.0
        b[-1, 6] = 0.0
        b[-1, 9] = 1.0
        ref = np.r_[np.full(18, 0.18), np.zeros(75)]
        a = release_score(b, ref)
        self.assertAlmostEqual(a["error"], -np.degrees(0.18 * 0.36))
        with self.assertRaises(ValueError):
            release_score(b[:-25], ref)
        with self.assertRaises(ValueError):
            release_score(b, ref[::-1])
