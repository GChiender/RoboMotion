import unittest
from crosscheck import eligible, recovery, summarize, aggregate
from review import BASE, rows


class Intersection(unittest.TestCase):
    def test_agreement_needs_same_action_sign(self):
        def example(i, sgn, v):
            return dict(
                case=str(i),
                mode="wheel",
                window="all",
                sign=str(sgn),
                mu="0.7",
                angle_gain=v,
                return_gain=v + 0.001,
                peak_gain=0.02,
                xy_gain=0.0,
                tilt_gain=0.0,
            )

        a = [example(1, 1, 0.02), example(1, -1, -0.02), example(2, 1, 0.015)]
        b = [example(1, 1, -0.02), example(1, -1, 0.02), example(2, 1, 0.01)]
        r = aggregate([a, b])
        self.assertEqual(summarize(r)["joint"]["profiles"], 1)
        with self.assertRaises(ValueError):
            aggregate([a, a + a])
        with self.assertRaises(ValueError):
            aggregate([a, [{**b[0], "angle_gain": "NaN"}, *b[1:]]])
        with self.assertRaises(ValueError):
            aggregate([a, b[:-1]])

    def test_most_optimistic_bound_and_unmodified_replay(self):
        plan = eligible()
        jobs = plan["hip_early"]
        self.assertTrue(jobs)
        a = recovery(jobs[0])
        self.assertGreater(len(a), 1)
        self.assertTrue(all(not r["issue"] for r in a))
        self.assertEqual(a[0]["mode"], "none")
        self.assertTrue(all(r["label"] == "hip_early" for r in a))
