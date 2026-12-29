"""Negative tests for comparing different controller versions in one unchanged simulator."""

import unittest
from review import rows, BASE, ROOT, key, RAW_KEY
from pressure_review import combine, compare_pair, check_requests, counts


class MatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = rows(BASE / "firm/overview.csv")
        cls.new = rows(BASE / "sensed/overview.csv")
        cls.bad = rows(ROOT / "native_left/expanded.csv")

    def test_failed_episodes_are_never_scored_as_zero(self):
        a = counts(self.bad)
        self.assertEqual(a["failed"], 175)
        self.assertEqual(a["complete"], 3065)
        self.assertEqual(a["failures_by_mu"], {"0.5": 19, "0.7": 29, "0.9": 127})
        self.assertEqual(a["failed_without_trace"], 70)

    def test_intact_inputs_accepted_and_gains(self):
        for r, b in zip(self.new, self.old, strict=True):
            compare_pair(r, b)
            check_requests(r)
            for name in ("accepted_sha", "ref_sha", "gain_sha"):
                with self.assertRaises(ValueError):
                    compare_pair({**r, name: "1" * 64}, b)
            for name in ("cmd_sha", "ref_sha", "accepted_sha"):
                with self.assertRaises(ValueError):
                    check_requests({**r, name: "1" * 64})

    def test_missing_old_trace_permits_only_known_failures(self):
        cur = self.new[0]
        base = {**self.old[0], "accepted_sha": ""}
        with self.assertRaises(ValueError):
            compare_pair(cur, base)
        with self.assertRaises(ValueError):
            compare_pair(cur, {**base, "status": "unexplained"})
        with self.assertRaises(ValueError):
            compare_pair({**cur, "status": "limit_or_stop"}, self.old[0])

    def test_repeat_must_match_all_values(self):
        cur = self.new[0]
        k = key(cur, RAW_KEY)
        a = {k: cur}
        self.assertEqual(combine(a, {k: {**cur, "group": "other"}}), 1)
        self.assertEqual(len(a), 1)
        for item in ("error", "pre_peak", "gain_sha", "controller"):
            with self.assertRaises(ValueError):
                combine(a, {k: {**cur, item: "bad"}})

    def test_failed_unseen_rows_are_kept_in_table(self):
        from pressure_review import checks

        outcome, data = checks()
        self.assertEqual(len(data), 3936)
        rejected = [r for r in data if r["sensed"] != "ok"]
        self.assertEqual(len(rejected), 4)
        self.assertEqual({r["group"] for r in rejected}, {"unused"})
        self.assertTrue(all(r["error"] == r["pre_peak"] == "" for r in rejected))
