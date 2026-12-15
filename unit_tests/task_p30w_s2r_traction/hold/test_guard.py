import unittest

class Envelope(unittest.TestCase):
    def test_constant_acceleration(self):
        from s2r_traction.hold_guard import margin
        self.assertGreater(margin((.0092,0.),(.0099,0.)),.01025)
        self.assertGreater(margin((0.,0.),(.0,.0)),.00014)
        self.assertGreater(margin((0.,.01),(.0,.008)),.008)

    def test_revoke_when_averages_hide_edge(self):
        from s2r_traction.hold_guard import Conservative
        m=Conservative(True)
        for t in range(-1000,0,20):m.observe(t,(0.,0.),0.,t,t-5)
        self.assertTrue(m.stop)
        m.blocked=True
        m.since=-240
        m.observe(0,(.00018,0.),0.,0,-5)
        self.assertFalse(m.stop)
        self.assertIsNone(m.since)
        self.assertEqual(len(m.resets),1)
