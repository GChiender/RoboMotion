import unittest
from unittest.mock import patch
import math
import release_bound
import test_release_bound as prior
import fading
from core_v03.controller import LOW, DT
from review import BASE, rows
from joint_guard import data
from guard_review import detail, ident


class Decision(unittest.TestCase):
    def test_change_is_directional_and_large_enough(self):
        for s in (-1, 1):

            def f(old, new=0.003, v=0.398, L=0.021):
                route = fading.Fading.__new__(fading.Fading)
                route.older = None if old is None else s * old
                result = route.criterion(s, s * L, s * v, s * new)
                self.assertEqual(result, route.area_veto)
                self.assertEqual(route.proposed, result)
                return result

            self.assertTrue(f(0.003 + DT * LOW + 1e-12))
            for old in [
                None,
                math.inf,
                math.nan,
                0.003 + DT * LOW - 1e-12,
                -0.004,
                0.002,
            ]:
                self.assertFalse(f(old))
            self.assertFalse(f(0.03, L=0.019))
            self.assertFalse(f(0.03, v=-0.398))
            self.assertFalse(f(0.03, v=0.15))

    def test_two_negative_previews_still_allowed(self):
        for s in (-1, 1):
            route = fading.Fading.__new__(fading.Fading)
            route.older = -0.009 * s
            self.assertTrue(route.criterion(s, 0.008 * s, 0.33 * s, -0.007 * s))
            self.assertFalse(route.area_veto)

    def test_equal_prefix_advance(self):
        reference = detail(data(BASE / "reserve_stress"))
        cases = rows(BASE / "observed_stress.csv")
        with fading.activate():
            for k in [
                prior.ONE,
                ident(min(cases, key=lambda r: float(r["decline_deg"]))),
            ]:
                a = fading.suite.step((fading.NAME, *k))
                self.assertEqual(a["prior_sha"], reference[k]["prior_sha"])
                self.assertFalse(a["extended_failed"])
                self.assertEqual(a["area_veto"], int(k == prior.ONE))
                self.assertEqual(
                    a["final_mit"] == reference[k]["final_mit"], k == prior.ONE
                )

    def test_interruptions(self):
        with patch.object(release_bound, "Reserved", fading.Fading):
            prior.Interruption().test_fault_at_either_boundary()
