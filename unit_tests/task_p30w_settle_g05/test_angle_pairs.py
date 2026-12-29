from angle_pairs import selection, paired, inspect, pair_summary
from short_forecast import INPUTS
import unittest


class AnglePairs(unittest.TestCase):
    def test_distinct(self):
        cases = selection()
        self.assertEqual(len(cases), 480)
        self.assertEqual(len(set(cases)), len(cases))
        self.assertTrue(set(cases).isdisjoint(INPUTS))
        self.assertEqual({abs(v[-1]) for v in cases}, {59, 60, 61})

    def test_first_sample_on_development(self):
        records = [paired(("nominal", 0.5, 60)), paired(("nominal", 0.7, -60))]
        self.assertTrue(records[0]["held"])
        self.assertFalse(records[1]["held"])
        self.assertEqual(pair_summary(records, "start")["n"], 2)
        broken = dict(records[0], new_sha=records[0]["old_sha"])
        with self.assertRaises(ValueError):
            inspect(broken)
        with self.assertRaises(ValueError):
            inspect(dict(records[0], new_late_deg=3.4))
