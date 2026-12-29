from review import BASE, rows
from joint_guard import data
from guard_review import detail, ident
import unittest
from costs import delta, bind_unbounded, pressure, metrics, paired_terms
from test_release_bound import ONE


class Tradeoffs(unittest.TestCase):
    def test_comparison(self):
        self.assertEqual(delta(-2.0, 1.0), -1.0)
        a = detail(data(BASE / "sustained_stress"))[ONE]
        b = detail(data(BASE / "fading_stress"))[ONE]
        r = paired_terms("sustained", a, b, "stress-00236")
        self.assertTrue(r["angle_gain"])
        self.assertTrue(r["distance_gain"])
        self.assertFalse(r["distance_cost"] or r["load_cost"])
        self.assertLess(r["delta_abs10"], -0.37)
        self.assertEqual(r["resolved"], 1)
        for f in [
            "prior_sha",
            "label",
            "target_deg",
            "first_s",
            "gap_turn",
            "g",
            "sign",
        ]:
            with self.subTest(field=f), self.assertRaises(ValueError):
                paired_terms("sustained", a, dict(b, **{f: 0}), "stress-00236")

    def test_recover_rows(self):
        original = rows(BASE / "results/bounded_comparison.csv")
        snap = rows(BASE / "results/heading_episodes.csv")
        ref = {
            (
                "nominal",
                tuple(
                    type(v)(r[k])
                    for v, k in zip((1, 0.0, 0.0, 1, 1, 1), "sign mu r n g m".split())
                ),
            ): r
            for r in snap
        }
        matched = bind_unbounded(original, ref)
        q = pressure(matched)
        self.assertEqual(q["all"]["count"], 8431)
        self.assertEqual(q["all"]["metrics"]["cycle_rl_20n"]["decreased"], 8431)
        self.assertEqual(q["all"]["metrics"]["cycle_all_n"]["increased"], 1043)
        self.assertEqual(q["all"]["metrics"]["peak_xy"]["increased"], 2695)
        with self.assertRaises(ValueError):
            bind_unbounded(original[1:], ref)
        with self.assertRaises(ValueError):
            bind_unbounded([dict(original[0], heading_target=0)] + original[1:], ref)
        with self.assertRaises(ValueError):
            bind_unbounded(original[:1] + original[:-1], ref)

    def test_summaries(self):
        keys = [("nominal", (-1, 0.7, 1.3, 152, 1, 36)), ONE]
        a = detail(data(BASE / "sustained_stress"))
        b = detail(data(BASE / "fading_stress"))
        ds = [
            paired_terms("sustained", a[k], b[k], "stress-0000" + str(i + 1))
            for i, k in enumerate(keys)
        ]
        card = metrics("stress", ds)
        self.assertEqual(card["resolved"], 1)
        self.assertEqual(card["n"], 2)
        self.assertEqual(card["angle_gain"], 1)
