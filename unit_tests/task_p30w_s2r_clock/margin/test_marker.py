import unittest
from s2r_clock import margin_marker as m

class Camera(unittest.TestCase):
    def test_orthographic(self):
        z=m.snapshot([0.,0.,0.,1.,0.,0.,0.],0.,[0.,0.])
        self.assertEqual(z,(337.,512.,687.,512.))
        self.assertTrue(m.extra(z,0.,True))
        self.assertFalse(m.extra(z,0.))
    def test_hidden(self):
        for z in (None,(2.,3.,4.,4.),(0.,0.,float('nan'),0.)):
            self.assertFalse(m.extra(z,0.,True))
    def test_fail_nominal(self):
        self.assertFalse(m.extra((337.,512.,687.,512.),.087,True))
