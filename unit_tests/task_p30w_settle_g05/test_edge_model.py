import unittest
from edge_model import paired, cases, source, replay, measure
from collections import Counter


def event(lo, hi, channel="dq"):
    return dict(status="estimated", interval_ms=(lo, hi), delay_ms=hi, channel=channel)


class Edge(unittest.TestCase):
    def test_interval(self):
        r = event(3.1, 5.1)
        self.assertEqual(paired(r, event(5.1, 7.1))["screen"], "inside")
        self.assertEqual(paired(r, event(6.1, 8.1))["screen"], "overlap")
        self.assertEqual(paired(r, event(9.2, 11.2))["screen"], "outside")
        self.assertEqual(paired(r, event(0.0, 1.0, "q"))["screen"], "different_channel")
        self.assertEqual(paired(r, dict(status="preexisting_motion"))["delta_ms"], "")
        self.assertEqual(paired(r, event(0.1, 2.1))["point_inside"], 1)
        self.assertEqual(paired(r, event(9.2, 11.2))["point_inside"], 0)
        with self.assertRaises(ValueError):
            paired(r, event(6.0, 2.0))
        with self.assertRaises(ValueError):
            paired(r, event(1.0, float("nan")))

    def test_design(self):
        a = cases()
        self.assertEqual(len(set(a)), 96)
        self.assertEqual(Counter(k[0] for k in a), dict(D02=48, D05=48))
        self.assertEqual(len(set(q[2] for q in a)), 8)

    def test_replay(self):
        d = source()
        for name, n in [("D02", 4), ("D05", 2)]:
            k = (name, 0.7, "nominal", 0)
            z = replay(d, k)
            cases = measure(d, k, z)
            self.assertEqual(len(cases), n)
            z["applied"][1, 4, 0] += 0.001
            with self.assertRaises(ValueError):
                measure(d, k, z)
