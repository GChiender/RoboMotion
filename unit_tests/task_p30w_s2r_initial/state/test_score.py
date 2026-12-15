import unittest
from s2r_initial import state_score as q
import numpy as np

class Score(unittest.TestCase):
    def test_fit(self):
        with self.assertRaises(ValueError):q.rank({'D1':1.,'D2':.02,'CL2':1.,'CR1':1.})
        self.assertAlmostEqual(q.rank({'D1':2.,'CL2':1.,'CR1':1.}),1.7)
    def test_loss_guard(self):
        with self.assertRaises(ValueError):q.loss({'stable':False})
    def test_turn(self):
        self.assertEqual(q.signed('D2',1),'D2R')
        self.assertEqual(q.signed('CL2',0),'CL2')
    def test_angles(self):
        t=np.deg2rad([179.,-179.,-176.])*.5
        a=np.c_[t*0,t*0,np.sin(t),np.cos(t)]
        b=np.c_[t*0,t*0,t*0,np.ones(3)]
        np.testing.assert_allclose(q.relative_angle(a,b),[0,2,5],atol=1e-10)
    def test_threshold(self):
        self.assertEqual(q.passes(np.tile([.02,.02,.02,.15],4)),16)
        y=np.zeros(16);y[5]=.021;y[7]=.151
        self.assertEqual(q.passes(y),14)
