import unittest
from timing_pairs import scheduled, check_one, assess


class PairedTiming(unittest.TestCase):
    def test_nominal_rollout_matches_both_signs(self):
        a = scheduled("nominal")
        self.assertEqual(len(a), 483)
        self.assertEqual(sum(len(q[-1]) for q in a), 2940)
        d = check_one(a[0])
        self.assertEqual(len(d), len(a[0][-1]))
        self.assertTrue(all(r["source_equal"] and not r["issue"] for r in d))

    def test_sign_never_flips_to_win_a_point(self):
        self.assertTrue(assess([(0.8, 0.3, -1.0), (0.1, 0.01, -0.3)])["positive"])
        self.assertFalse(assess([(0.8, 0.3, -1.0), (0.1, 0.11, -0.01)])["any"])
        self.assertFalse(assess([(0.5, 0.5, -0.5)])["any"])
        for d in ([], [(0.2, 0.3, float("nan"))], [(0.4, float("inf"), 0.2)]):
            with self.assertRaises(ValueError):
                assess(d)


class SegmentDelay(unittest.TestCase):
    def test_permutation_reconstruction(self):
        from segment_delay import contribution
        from itertools import product

        values = {
            "".join(map(str, a)): 3 + 2 * a[0] - a[1] + 6 * a[1] * a[2]
            for a in product((0, 1), repeat=3)
        }
        self.assertEqual(tuple(contribution(values)), (2, 2, 3))
        with self.assertRaises(ValueError):
            contribution({"000": 1, "111": 2})
        with self.assertRaises(ValueError):
            contribution({**values, "111": float("inf")})

    def test_two_endpoints_and_never_reinitialize(self):
        from segment_delay import segments, schedule

        q = next(
            q
            for q in schedule()
            if int(q[0]["case"]) == 88 and float(q[0]["mu"]) == 0.9
        )
        d = segments(q)
        self.assertEqual(len(d), 8)
        self.assertTrue(all(r["issue"] == 0 and r["active_ticks"] == 18 for r in d))
        compare = {r["bits"]: r for r in d}
        self.assertAlmostEqual(
            compare["111"]["error_deg"] - compare["000"]["error_deg"],
            4.0237217,
            places=6,
        )
        self.assertEqual(compare["010"]["entry"], compare["000"]["entry"])
        self.assertEqual(compare["110"]["release"], compare["111"]["release"])
