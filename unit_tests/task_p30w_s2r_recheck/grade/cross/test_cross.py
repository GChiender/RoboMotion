import unittest
class Cross(unittest.TestCase):
    def test_gate(self):
        from s2r_recheck.grade_cross import gate
        self.assertFalse(gate(.135,.8,False))
        self.assertFalse(gate(.136,.75,False))
        self.assertFalse(gate(.136,.8,True))
        self.assertTrue(gate(.136,.8,False))

class Audit(unittest.TestCase):
    def test_center(self):
        from s2r_recheck.grade_cross_check import person
        import numpy as np
        p=person(dict(xy=[1.,2.],heading=0.))
        self.assertEqual(p.shape,(110,2))
        np.testing.assert_allclose(p[54],[2.16,2.0])
        self.assertTrue(np.all(np.diff(p[:,1])>0))
