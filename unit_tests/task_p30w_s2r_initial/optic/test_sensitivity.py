import unittest

class TestSensitivity(unittest.TestCase):
    def test_common_clock(self):
        from s2r_initial.optic_sensitivity import bias
        self.assertEqual(bias(lambda t:t*5, 1,11,50,20),0)
    def test_native_stop(self):
        from s2r_initial.optic_sensitivity import first
        self.assertEqual(first([.1,.2,.7,.1,.3,.3],.8),0)
        self.assertIsNone(first([.1,.2,.7,.1,.3,.3],.5))
    def test_full_turn(self):
        from s2r_initial.optic_sensitivity import endpoint
        self.assertAlmostEqual(endpoint(2500,1300,1,1300,1),360*2500/1300)
        self.assertAlmostEqual(endpoint(-2500,1300,1,1300,-1),-360*2500/1300)
