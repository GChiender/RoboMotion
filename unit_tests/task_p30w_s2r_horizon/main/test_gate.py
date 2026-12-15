import unittest
from s2r_horizon import gate

class Margin(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(gate.admit([0,0,1.75,0,0],True,1),0)
    def test_above(self):
        self.assertEqual(gate.admit([0,0,1.75001,0,0],True,1),2)
    def test_gross(self):
        self.assertEqual(gate.admit([-1,.8,.7,.1,.2],True,1),1)
    def test_limits(self):
        self.assertEqual(gate.admit([0,2,0,0,0],False,0),0)
    def test_invalid(self):
        for m in [float('inf'),float('nan'),-1]:
            self.assertEqual(gate.admit([0,2,0,0,0],True,m),0)

class Sequence(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(gate.conservative(range(10)),9)
        self.assertEqual(gate.conservative([-2,-1]),0)
        self.assertEqual(gate.conservative(range(59)),53)
    def test_bad_data(self):
        for bad in [[],[1,float('nan')],[1,float('inf')],[[1,2]]]:
            with self.assertRaises(ValueError):gate.conservative(bad)
    def tick(self,a,at,permit=True,target=1.):
        return a.tick(at,0.,0.,(target,0.),0.,[.15,0.,.03],permit)
    def trial(self,gain):
        from unittest.mock import patch
        a=gate.Screen(object(),1)
        with patch.object(gate.c,'predict',return_value=(2,True,[0.,0.,gain,0.,0.])):
            for i in range(12):v=self.tick(a,.851+.003*i)
        return a,v
    def test_no_revive(self):
        a,v=self.trial(1.2)
        self.assertEqual(a.action,0)
        self.assertEqual(v,self.tick(a,.9))
        self.assertEqual(v,[.15,0.,.03])
    def test_permission(self):
        a,v=self.trial(2.2)
        self.assertGreater(v[2],.03)
        self.assertEqual(self.tick(a,.9,False),[0.,0.,0.])
        self.assertEqual(self.tick(a,.903),[.15,0.,.03])
    def test_target(self):
        a,_=self.trial(3.)
        self.assertEqual(self.tick(a,.903,target=1.01),[.15,0.,.03])
    def test_outside(self):
        a,_=self.trial(3.)
        self.assertEqual(self.tick(a,.965),[.15,0.,.03])
