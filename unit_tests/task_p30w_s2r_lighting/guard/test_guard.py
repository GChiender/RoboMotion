import unittest
import numpy as np
from s2r_lighting import guard_eval as ge


def picture():
    x = np.full((54, 96, 3), 48, np.uint8)
    x[27:] = 175
    return x


class Guard(unittest.TestCase):
    def test_conservative(self):
        x = picture()
        for code in (0, 1, 2):
            self.assertEqual(ge.flag(x, code), code)
        x[:, :6] = 228
        self.assertEqual([ge.flag(x, i) for i in range(3)], [2, 1, 2])

    def test_height_width_no_template(self):
        x = picture()
        x[10:42, :4] = (27, 220, 4)
        self.assertEqual(ge.score(x), 32)
        self.assertEqual(ge.score(x[:, ::-1, ::-1]), 32)
        x[23:42] = 175
        self.assertEqual(ge.score(x), 13)
        self.assertEqual(ge.flag(x, 0), 0)

    def test_robust_to_repeating_edges_and_small_noise(self):
        x = picture()
        x[:, ::2] = 2
        self.assertEqual(ge.score(x), 0)
        x = np.random.default_rng(9).integers(100, 121, (54, 96, 3), dtype=np.uint8)
        self.assertEqual(ge.score(x), 0)

    def test_invalid(self):
        self.assertEqual(ge.flag(None, 1), 1)
        self.assertEqual(ge.flag(None, 0), 2)
        self.assertEqual(ge.flag(picture(), True), 2)
        self.assertEqual(ge.flag(picture()[2:], 0), 2)
        self.assertEqual(ge.flag(picture().astype(float), 0), 2)

    def test_tie_and_priority(self):
        # Tuples of raw-image scores and injected scores, filtered to old vote 0.
        self.assertEqual(ge.choose([([0], [31, 31])]), 28)
        self.assertEqual(ge.choose([([21], [21, 25, 30])]), 24)
        self.assertEqual(ge.choose([([26], [21, 25, 30])]), 28)

class Border(unittest.TestCase):
    def test_wall_seam_with_broad_interior_contrast(self):
        x = picture()
        x[:, :10] = 240
        x[:, :8:3] = 70
        self.assertEqual(ge.score(x), 0)

class Accounting(unittest.TestCase):
    def test_pairs_use_dual_clear_bases(self):
        from s2r_lighting.guard_run import effect
        z = effect([(0, 0, 0, 2), (0, 2, 0, 2), (1, 1, 0, 0), (0, 0, 2, 2), (0, 0, 1, 1)])
        self.assertIsNotNone(z)
        self.assertEqual((z['n'], z['base_clear'], z['overlay_old2'], z['extra2'], z['miss'], z['alarm']),
                         (5, 3, 1, 1, 0, 1))
        with self.assertRaises(ValueError):
            effect([(0, 0, 2, 0)])

    def test_rgb_recount(self):
        from s2r_lighting.guard_sim import recount
        a = picture()
        self.assertEqual(recount(a, 0, 0), 0)
        a[:, :12] = 150
        self.assertEqual(recount(a, 0, 2), 2)
        a[40:44, 22:26] = [180, 30, 10]
        self.assertEqual(recount(a, 1, 1), 1)
        with self.assertRaises(ValueError):
            recount(a, 0, 2)

    def test_streak_at_sampling_cadence(self):
        from s2r_lighting.guard_sim import streak
        self.assertEqual(streak([0, 1000, 3000], 1000), (2, 2))
        self.assertEqual(streak([0, 1000, 3000], 100), (3, 1))
        self.assertEqual(streak([], 1000), (0, 0))
