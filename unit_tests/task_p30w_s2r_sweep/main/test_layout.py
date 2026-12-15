import unittest
from s2r_sweep import layout as l

class Parking(unittest.TestCase):
    def test_dock(self):
        scene=dict(start=l.HOME,points=[[7.6,5.6],[10.,2.],[10.,10.]],size=[13,11.2],boxes=[])
        legs=l.route_for(scene,True)
        self.assertEqual(legs[-1][-2:],[[.8,5.6],l.HOME])
    def test_sides(self):
        self.assertEqual(l.area(False),[4.2,3.4,5.,7.8,1.])
        self.assertEqual(l.area(True),[3.,2.,6.2,9.2,1.])
    def test_narrow_gap(self):
        scene=dict(start=l.HOME,points=[[7.6,5.6],[10.,2.],[10.,9.]],size=[13,11.2],boxes=[[3.,0.,6.,1.,1.],[3.,10.,6.,11.,1.]])
        self.assertTrue(l.route_for(scene,False))
        self.assertIsNone(l.route_for(scene,True))
