import unittest
from brake_coverage import build, compare, condition_set


class MatchedCommands(unittest.TestCase):
    def test_same_direction_for_every_condition(self):
        before = [2.2, -1.0]
        after = [2.0, -0.9]
        measured = compare(before, after)
        self.assertEqual(measured["above_before"], 1)
        self.assertEqual(measured["above_after"], 0)
        self.assertEqual(measured["recovered"], 1)
        self.assertEqual(compare([-1], [0.7])["recovered"], 0)
        for y in [[1.9], [1.7, -1.0], [1.9, float("nan")], [1.9, -1.05]]:
            with self.assertRaises(ValueError):
                compare(before, y)

    def test_condition_binding(self):
        from review import BASE, rows

        a = rows(BASE / "mid_times/profiles.csv")
        with self.assertRaises(ValueError):
            condition_set([a[0], *a[:-1]])
        with self.assertRaises(ValueError):
            condition_set([dict(a[0], goal="0"), *a[1:]])
        with self.assertRaises(ValueError):
            condition_set([dict(a[0], physical_sha="c" * 64), *a[1:]])

    def test_nominal_is_a_subset_and_action_gain_is_not_recovery(self):
        summary, tables = build()
        self.assertEqual(summary["at_stage"], [0, 321, 1147])
        self.assertEqual(summary["nominal_trials"], 600)
        self.assertEqual(summary["nominal_bad"], 140)
        self.assertEqual(summary["all_pass"], 107)
        self.assertEqual(summary["new_bad"], 13)
        self.assertEqual(summary["all_bad"], 14)
        self.assertEqual(summary["right"]["all_bad"], 0)
        self.assertEqual(summary["left"]["all_bad"], 14)
        self.assertEqual(len(tables["profiles"]), 200)
        self.assertEqual(len(tables["directions"]), 448)
        for metric, expected in [
            ("angle", (67, 32, 29)),
            ("joint", (49, 29, 26)),
            ("strict", (9, 9, 4)),
        ]:
            sub = summary[metric]
            self.assertEqual(
                (sub["covered"], sub["includes_failure"], sub["fewer"]), expected
            )
            self.assertEqual(sub["recovered"], 0)
        self.assertEqual(len(tables["strict"]), 12)
        for item in tables["strict"]:
            self.assertLess(item["peak_after"], item["peak_before"])
            self.assertGreater(item["above_after"], 0)
