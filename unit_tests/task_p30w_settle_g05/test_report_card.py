import unittest
from report_card import groups, source_data, build, check_links


class ReportCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = source_data()
        cls.by_filter = groups(cls.trials)

    def test_exact_freeze_and_filter_totals(self):
        s = self.by_filter
        self.assertEqual(len(s), 108)
        r = s["all/all/all"]
        self.assertEqual(r["n"], 4800)
        self.assertEqual(r["outside"], [0, 321, 1147])
        self.assertEqual(r["all_ok"], 107)
        self.assertEqual(r["all_bad"], 14)
        self.assertEqual(s["all/all/nominal"]["outside"][-1], 140)
        self.assertEqual(s["left/all/all"]["outside"][-1], 811)
        self.assertEqual(s["right/all/all"]["outside"][-1], 336)
        self.assertEqual(s["left/0.7/all_late"]["n"], 100)
        for k, v in s.items():
            self.assertEqual(sum(v["hist"]), v["n"])
            self.assertEqual(sum(v["hist"][-2:]), v["outside"][-1])
            self.assertEqual(
                v["worst"]["error"],
                v["max_abs"] if v["worst"]["error"] > 0 else -v["max_abs"],
            )

    def test_missing_or_duplicated_condition_or_bad_number(self):
        x = self.trials
        for a in (
            x[:-1],
            x[1:] + [x[-1]],
            x[1:] + [dict(x[0], at100="nan")],
            x[1:] + [dict(x[0], rate="0.35")],
            x[1:] + [dict(x[0], label="other")],
        ):
            with self.assertRaises(ValueError):
                groups(a)

    def test_offline_and_guarded(self):
        html = build()
        self.assertIn("default-src 'none'", html)
        self.assertIn("G05 暂缓", html)
        self.assertIn("实录与步长复核.html", html)
        self.assertNotIn("http", html.replace("http-equiv", ""))
        with self.assertRaises(ValueError):
            check_links('<a href="../external">a</a>')
        with self.assertRaises(ValueError):
            check_links('<a href="https://example.invalid">b</a>')


class EarlierRegression(unittest.TestCase):
    def test_same_first_leg_is_a_separate_pair(self):
        from report_card import prior_comparison

        result = prior_comparison()
        rows = result["motions"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows["timed"]["first_deg"], rows["angle"]["first_deg"])
        self.assertNotEqual(rows["timed"]["first_deg"], rows["both"]["first_deg"])
        self.assertAlmostEqual(rows["angle"]["end_deg"], 74.17494133590515, places=5)
        self.assertEqual(result["better"], 8431)
        self.assertEqual(result["raised"], 1043)
        self.assertEqual(result["shift"], 2695)
        self.assertAlmostEqual(result["mean_after"], 10.713825, places=5)

    def test_same_observed_prefix_can_have_different_raw_demand(self):
        from report_card import prefix_check, BASE
        import numpy as np

        traces = []
        for name in ("timed", "angle"):
            with np.load(
                BASE / "decision_runs" / (name + "_0.9_-1.3_150_50.npz"),
                allow_pickle=False,
            ) as f:
                traces.append(dict(f))
        self.assertEqual(
            prefix_check(*traces),
            dict(start=151, shared=201, samples=8040, request_diff=True),
        )
        first, second = traces
        for k in ("body", "normal", "accepted", "mit", "yaw"):
            changed = second[k].copy()
            changed[8039 if k in ("body", "normal") else 200] += 0.0000001
            with self.assertRaises(ValueError):
                prefix_check(first, dict(second, **{k: changed}))
        with self.assertRaises(ValueError):
            prefix_check(first, first)
