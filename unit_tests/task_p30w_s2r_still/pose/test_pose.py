import unittest
import numpy as np
from s2r_still import pose_eval as pe


class Metrics(unittest.TestCase):
    def test_heading_wrap_and_position(self):
        a = np.zeros((81, 13))
        theta=np.deg2rad(np.linspace(179, 181, len(a)))
        a[:, 3] = np.cos(theta/2)
        a[:, 6] = np.sin(theta/2)
        a[:, 0] = np.linspace(0, .024, len(a))
        z = pe.summarize(a, [0., 0., np.pi])
        self.assertIsNotNone(z)
        self.assertAlmostEqual(z['turn_deg'], 2.)
        self.assertAlmostEqual(z['goal_mm'], 24.)
        self.assertAlmostEqual(z['goal_deg'], 1.)

    def test_missing(self):
        with self.assertRaises(ValueError):
            pe.summarize(np.zeros((40, 13)), [0., 0., 0.])


from s2r_still import pose


def stand(rule, command, rates, cap=True):
    x = np.zeros(12)
    x[0] = .4
    rule.update(np.array(command), False, 0., x)
    return [rule.update(np.zeros(3), cap, w, np.zeros(12)) for w in rates]


class Pose(unittest.TestCase):
    def test_delay_deadband_and_limit(self):
        a = stand(pose.Rule(), [.01, 0, 0], [-.1]*18+[-.3]*20)
        self.assertIsNotNone(a[-1])
        np.testing.assert_array_equal(a[17], 0)
        np.testing.assert_allclose(a[-1][:4], [-.03, -.03, .03, .03])
        np.testing.assert_array_equal(a[-1][4:], 0)

    def test_no_late_trigger(self):
        a = stand(pose.Rule(), [.01, 0, 0], [0.]*20+[.3]*30)
        self.assertIsNotNone(a[-1])
        np.testing.assert_array_equal(a[-1], 0)

    def test_no_turn_reverse_or_noncap(self):
        for cmd, cap in [([.01, 0, .01], True), ([-.01, 0, 0], True), ([.01, 0, 0], False)]:
            a = stand(pose.Rule(), cmd, [.2]*30, cap)
            self.assertIsNotNone(a[-1])
            np.testing.assert_array_equal(a[-1], 0)

    def test_action_release(self):
        rule = pose.Rule()
        y = stand(rule, [.01, 0, 0], [.2]*30)
        self.assertIsNotNone(y[-1])
        raw = np.zeros(12)
        self.assertIs(rule.update(np.array([.05, 0, 0]), False, .1, raw), raw)
        np.testing.assert_array_equal(rule.update(np.zeros(3), True, 0., raw), 0)

    def test_independent_reconstruction(self):
        v = np.zeros((54, 3)); v[[0, 25, 27], 0] = .01
        zero = v[:, 0] == 0
        raw = np.zeros((54, 12)); raw[~zero, 0] = .35
        gz = np.linspace(-.35, .35, len(v))
        expected = pose.reconstruct(raw, gz, zero, zero, v, None)
        self.assertIsNotNone(expected)
        rule = pose.Rule()
        actual = [rule.update(u, z, g, a) for u, z, g, a in zip(v, zero, gz, raw)]
        np.testing.assert_allclose(actual, expected[0], atol=1e-14)
        self.assertEqual(list(expected[1]), [1, 26, 28])
