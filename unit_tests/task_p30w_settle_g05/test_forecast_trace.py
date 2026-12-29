import unittest
from forecast_trace import trace, group
from review import BASE
from guard_review import detail
from joint_guard import data


class Reconstruct(unittest.TestCase):
    def test_observations(self):
        k = "all_4ms", (-1, 0.7, 1.3, 152, 1, 36)
        q = detail(data(BASE / "reserve_stress"))[k]
        r = trace((k, q))
        self.assertAlmostEqual(r["rate"], 0.398, 2)
        self.assertAlmostEqual(r["left_deg"], 1.20, 2)
        self.assertGreater(r["older_deg"], r["recent_deg"])
        self.assertEqual(q["final_mit"], r["mit"])
