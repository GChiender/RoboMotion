import unittest
from s2r_hipphase.plant_stats import average
class EqualClips(unittest.TestCase):
    def test_rms(self):
        self.assertAlmostEqual(average([[{'x':0.}],[{'x':1.}]*10],'x'),.5**.5)
    def test_bias(self):
        self.assertAlmostEqual(average([[{'hip_bias_FR':-1.}],[{'hip_bias_FR':.5}]*10],'hip_bias_FR'),-.25)
    def test_missing(self):
        with self.assertRaises(ValueError):average([[],[{'x':1}]],'x')
    def test_nan(self):
        with self.assertRaises(ValueError):average([[{'x':float('nan')}]],'x')
