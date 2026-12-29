import unittest
from entry_extremes import requested, merge, lookup
from entry_proof import CASE


class Extremes(unittest.TestCase):
    def test_unique_requested(self):
        base = dict(
            case="short-02073", reason="rejected", version="horizon", scope="screen"
        )
        alt = dict(base, version="ramp", reason="over")
        table = requested("screen", [base, alt])
        self.assertEqual(len(table), 3)
        self.assertEqual(table[0], ("fading", "short-02073"))
        self.assertTrue(("ramp", "short-02073") in table)
        for bad in [
            [base, base],
            [dict(base, scope="development")],
            [dict(base, case="../folder")],
            [dict(base, version="fading")],
        ]:
            with self.assertRaises(ValueError):
                requested("screen", bad)

    def test_mapping(self):
        self.assertEqual(lookup()["short-02073"], CASE)
        self.assertEqual(len(lookup()), 26366)

    def test_raw_signature(self):
        a = dict(sender="horizon", fail=1, wheel=1, wheel_tick=353)
        self.assertEqual(merge("short-02073", "horizon", a)["wheel_tick"], 353)
        with self.assertRaises(ValueError):
            merge("short-02073", "ramp", a)

    def test_plan_reads_rows_with_both_reasons(self):
        from unittest.mock import patch

        from entry_extremes import selected
        from entry_report import pairs_for, extreme_cases
        from approach_batch import HERE, prior
        from joint_guard import data
        from guard_review import detail

        reference = prior.reference()
        horizon = detail(data(HERE / "horizon_screen"))
        pairs = pairs_for("screen", {CASE: reference[CASE]}, {CASE: horizon[CASE]})
        plan = [
            dict(case=case, version="horizon", scope="screen", reason=reason)
            for case, reason in extreme_cases(pairs).items()
        ]
        self.assertEqual(pairs[0]["old_reason"], "")
        strings = [{k: str(v) for k, v in row.items()} for row in pairs]
        with patch("entry_extremes.rows", side_effect=[plan, strings]):
            self.assertEqual(selected("screen"), requested("screen", plan))
        with patch(
            "entry_extremes.rows", side_effect=[plan, [dict(strings[0], gap_turn="")]]
        ):
            with self.assertRaises(ValueError):
                selected("screen")
