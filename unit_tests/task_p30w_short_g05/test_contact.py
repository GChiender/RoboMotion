import unittest
from fixed_cases import schedule
from baseline.short_history import observe
from check_grid import warm
from brake_contact import BrakeContact
from contact_candidate import ContactCandidate
from test_handover import apply


class ContactRegression(unittest.TestCase):
    def run_turn(self, cls, shape, gap):
        n = 150 if shape == "step" else 250
        before, after, stand = schedule(shape, -1.3, n, gap, 1, n)
        return observe(warm(0.9, before, cls), after, stand)

    def test_preserve_post_brake_support(self):
        self.assertEqual(
            self.run_turn(ContactCandidate, "step", 26)["outcome"], "attitude_reject"
        )
        r = self.run_turn(BrakeContact, "step", 26)
        self.assertEqual((r["stopped"], r["clips"], r["wheel_limit"]), (1, 0, 0))

    def test_early_direct_and_shaped(self):
        for sh, g, cap in (("step", 12, 1045.70), ("smooth", 4, 948.33)):
            with self.subTest(shape=sh):
                r = self.run_turn(BrakeContact, sh, g)
                self.assertEqual(
                    (r["stopped"], r["clips"], r["wheel_limit"]), (1, 0, 0)
                )
                self.assertLess(r["rl_peak480_n"], cap)
                self.assertLess(abs(r["error"]), 2.1)

    def test_reset_brake_and_guard(self):
        c = BrakeContact()
        for z in [-1.3] * 150 + [0.0] * 9 + [-1.3]:
            apply(c, z)
        self.assertTrue(c.in_brake)
        c.reset()
        self.assertFalse(c.in_brake)
        with self.assertRaises(ValueError):
            apply(c, -1.3, g=-0.6)
