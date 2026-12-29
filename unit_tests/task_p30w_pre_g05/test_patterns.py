import unittest
import numpy as np
import patterns as p


class Patterns(unittest.TestCase):
    def test_five_patterns(self):
        all_actions = p.actions()
        self.assertEqual(len(all_actions), 5)
        self.assertEqual(
            sorted(np.count_nonzero(g) for g in all_actions.values()), [4, 4, 8, 8, 16]
        )
        self.assertEqual(len({g.tobytes() for g in all_actions.values()}), 5)
        for g in all_actions.values():
            self.assertAlmostEqual(max(abs(g)), 1.0)
            self.assertAlmostEqual(sum(g[12:]), 0)
            self.assertAlmostEqual(sum(g[0:4]), 0)
            np.testing.assert_array_equal(g[4:8] + 0.5 * g[8:12], np.zeros(4))

    def test_all_sequences_respect_slew(self):
        schedules = p.schedules(1)
        self.assertEqual(len(schedules), 30)
        for (k, s, d), matrix in schedules.items():
            self.assertEqual(matrix.shape, (18, 16))
            self.assertLessEqual(np.abs(matrix).max(), 0.2)
            self.assertLessEqual(
                abs(
                    np.diff(
                        np.vstack((np.zeros(16), np.tanh(matrix), np.zeros(16))), axis=0
                    )
                ).max(),
                0.25,
            )
            np.testing.assert_array_equal(-matrix, schedules[k, s, -d])
            np.testing.assert_array_equal(-matrix, p.schedules(-1)[k, s, d])
            self.assertEqual(
                np.count_nonzero(matrix.any(axis=1)), 18 if s == "all" else 9
            )

    def test_signed_crossing(self):
        self.assertTrue(p.reaches(1.0, 3.0, 2.0))
        self.assertTrue(p.reaches(-1.0, -3.0, -2.0))
        self.assertFalse(p.reaches(1.0, 0.0, 2.0))
        self.assertFalse(p.reaches(1.0, 1.0, 2.0))
