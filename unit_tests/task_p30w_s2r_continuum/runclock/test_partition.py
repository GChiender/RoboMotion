import unittest
from s2r_continuum.runclock import partition,MS
def pair(i,t):
    return (i,t*MS,(t+5)*MS,(t+35)*MS,(t+137)*MS,100)
class Partition(unittest.TestCase):
    def test_previous_exposure_quarantined(self):
        p=partition([pair(i,x) for i,x in enumerate([-70,-3,50,3140,3210],7)],0)
        self.assertEqual([x[0] for x in p['mixed']],[8])
        self.assertEqual([x[0] for x in p['warm']],[9,10])
        self.assertEqual([x[0] for x in p['active']],[11])
    def test_no_skip(self):
        with self.assertRaises(ValueError):partition([pair(7,1),pair(9,70)],0)
    def test_no_preknowledge(self):
        with self.assertRaises(ValueError):partition([pair(7,1),(8,)+pair(8,5)[1:]],0)
    def test_no_rounding(self):
        with self.assertRaises(ValueError):partition([],13)
