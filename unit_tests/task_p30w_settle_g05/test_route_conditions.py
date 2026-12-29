import unittest
from review import rows, BASE
from route_conditions import jobs, validate
from route_probe import CASES


class AlternateDynamics(unittest.TestCase):
    def test_no_lost_layout_or_timing(self):
        a = jobs("site")
        b = jobs("driver")
        self.assertEqual(len(set(a)), 68)
        self.assertEqual(len(set(b)), 88)
        self.assertEqual({k for _, k in b}, set(CASES))

    def test_score_does_not_ignore_layout_contact_or_pre_limits(self):
        a = rows(BASE / "stop_trace/examples.csv")[0]
        for r in [dict(a, hit="", clearance_m="0.4"), dict(a, hit="", clearance_m="")]:
            validate(r)
            for edits in (
                dict(hit="obstacle"),
                dict(clearance_m="-0.0001"),
                dict(cycle_wz="1.3001"),
                dict(pre="1"),
                dict(quiet500="0"),
            ):
                with self.assertRaises(ValueError):
                    validate({**r, **edits})
