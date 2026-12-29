import unittest
from review import ROOT, BASE, rows
from net_review import coherent, angle_values, sections


class AngleAudit(unittest.TestCase):
    def test_first_motion_and_gap_are_part_of_final_heading(self):
        r = (
            rows(BASE / "net_clips/results.csv")[2]
            if (BASE / "net_clips/results.csv").is_file()
            else rows(ROOT / "net_clips/results.csv")[2]
        )
        coherent(r)
        for change in (
            "first_error",
            "first_goal",
            "last_goal",
            "gap_turn",
            "relative_error",
            "internal_goal",
            "final_deg",
            "active_s",
            "clips",
            "cycle_psi_dot",
            "fr_peak_n",
            "accepted_peak",
            "pre_peak",
            "prior_sha",
        ):
            with self.subTest(field=change), self.assertRaises(ValueError):
                coherent({**r, change: "9999"})
        with self.assertRaises(ValueError):
            coherent({**r, "prior_sha": ""})

    def test_summary_of_early_controller_does_not_use_goal_error_alone(self):
        a = [
            r for r in rows(ROOT / "balanced/same_all.csv") if r["style"] == "waypoint"
        ]
        b = angle_values(a)
        self.assertEqual(b["cases"], 270)
        self.assertGreater(b["net_above_2"], 200)
        self.assertGreater(b["peak_abs_gap"], 4.0)
        self.assertEqual(b["relative_above_2"], 0)

    def test_rejected_case_cannot_be_scored_as_a_success(self):
        a = rows(BASE / "net_pilot/pilot_0000.csv")
        ok, bad = sections(a)
        self.assertEqual(len(ok), 71)
        self.assertEqual(len(bad), 1)
        with self.assertRaises(ValueError):
            sections([{**bad[0], "failed": "0"}])
