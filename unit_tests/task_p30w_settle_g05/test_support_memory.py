import unittest
from measure import straight
from anchor import Anchored
from posture import SupportTurn
from support_memory import Centered, tests, unexposed
from pressure_final import groups


class Release(unittest.TestCase):
    def test_roll_receding_no_clock_reset(self):
        k = ("step", 0.9, -1.3, 191, 5, 1, 150)
        self.assertEqual(straight(k, Anchored)["clips"], 6)
        self.assertEqual(straight(k, SupportTurn), straight(k, Centered))
        self.assertEqual(straight(k, Centered)["clips"], 0)

    def test_disjoint(self):
        earlier = {k for n in tests for k in groups(n)}
        extra = set(groups("extra"))
        self.assertEqual(len(extra & earlier), 75)
        self.assertEqual(len(unexposed()), 648)
        self.assertFalse(set(unexposed()) & earlier)
        self.assertEqual(
            set(unexposed()), (extra - earlier) | set(groups_replacements())
        )


def groups_replacements():
    from support_memory import inputs

    return inputs("extension")
