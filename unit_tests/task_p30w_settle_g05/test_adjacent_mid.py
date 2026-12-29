import unittest
from adjacent_mid import partners, inspect, counts, source


class Adjacent(unittest.TestCase):
    def test_duplicate_input_excluded(self):
        a = source()
        g = partners(a)
        self.assertEqual(len(g), 1920)
        for bad in (a[:-1], a + [a[6]], a[:-1] + [a[6]]):
            with self.assertRaises(ValueError):
                partners(bad)

    def test_same_goal_and_phases(self):
        x = partners(source())
        a, b = next(
            (u, v)
            for u, v in x
            if int(u["case"]) == 158 and u["label"] == "calf_late" and u["mu"] == "0.9"
        )
        row = inspect(a, b)
        self.assertEqual(row["case75"], 159)
        self.assertAlmostEqual(row["d_error"], -1.3979365553116567)
        self.assertAlmostEqual(row["clock_delta"], 0)
        self.assertTrue(row["later_larger"])
        with self.assertRaises(ValueError):
            inspect(b, a)
        with self.assertRaises(ValueError):
            inspect(a, {**b, "physical_sha": a["physical_sha"]})
        with self.assertRaises(ValueError):
            inspect(a, {**b, "at_zero": "0.1"})

    def test_over_threshold(self):
        x = counts(
            [
                dict(
                    d_error=v, d_at_zero=0, d_at100=0, later_larger=True, clock_delta=0
                )
                for v in (-1, 0.5, 0.5001, -1.01)
            ]
        )
        self.assertEqual((x["gt1"], x["gt05"]), (1, 3))
