import unittest, math
from s2r_rebound import pair
class Input(unittest.TestCase):
    def test_old_jitter_does_not_model_common_bias(self):
        self.assertEqual(pair.pulse('jitter',1000),(0.,math.radians(2.)))
    def test_linear_both_sides(self):
        for peak in (-3.,0.,.6,1.5,2.,3.):
            for mode in ('jitter','drift','blind'):
                for age,v in [(-1,0),(0,0),(500,.5),(1000,1),(1799,1),(1800,0)]:
                    self.assertEqual(pair.pulse(mode,age,peak),(0.,math.radians(peak*v)))
    def test_outage(self):
        for name,a,b in [('gap',0,1000),('late',1000,1800),('tail',1800,2400)]:
            self.assertFalse(pair.missing(a-1,name))
            self.assertTrue(pair.missing(a,name))
            self.assertTrue(pair.missing(b-1,name))
            self.assertFalse(pair.missing(b,name))
        self.assertTrue(pair.missing(30000,'lost'))
        self.assertFalse(pair.missing(30000,'ok'))
    def test_invalid(self):
        for f,args in [(pair.pulse,('old',0)),(pair.pulse,('blind',float('nan'))),
                       (pair.pulse,('blind',0,float('inf'))),(pair.missing,(0,'never'))]:
            with self.assertRaises(ValueError):f(*args)
