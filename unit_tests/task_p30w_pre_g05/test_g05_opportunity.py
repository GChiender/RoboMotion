import unittest
import affordance as ar


class Decel(unittest.TestCase):
    def test_hard_zero_never_gets_a_policy_action(self):
        self.assertFalse(ar.falling([0.0, 0.0, 0.36], [0.0, 0.0, 0.0]))
        self.assertFalse(ar.falling([0.0, 0.0, 0.36], [0.0, 0.0, -0.18]))
        self.assertFalse(ar.falling([0.1, 0.0, 0.36], [0.0, 0.0, 0.18]))
        self.assertFalse(ar.falling([0.0, 0.0, 0.36], [0.1, 0.0, 0.18]))
        self.assertTrue(ar.falling([0.0, 0.0, -0.36], [0.0, 0.0, -0.18]))
