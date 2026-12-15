import unittest,numpy as np
from s2r_legspeed.arms import *
class Arms(unittest.TestCase):
 def setUp(self):
    self.now=np.ones((16,6));self.old=self.now*0
 def test_hold(self):
    for i in range(40):
        got=choose([self.now],self.old,i,9)
        self.assertTrue((got[:4]==int(i>=8)).all())
        self.assertTrue((got[4:12]==int(i>=9)).all())
        self.assertTrue((got[12:]==1).all())
 def test_wrap(self):
    self.assertTrue((choose([self.now,2*self.now],self.old,41,4)[4:12]==1).all())
 def test_no_future(self):
    with self.assertRaises(ValueError):choose([self.now,self.now],self.old,39,0)
 def test_lag(self):
    with self.assertRaises(ValueError):choose([self.now],self.old,7,-1)
 def test_unchanged(self):
    choose([self.now],self.old,0,9)[5]=2;self.assertEqual(self.now[5,0],1)
 def test_raw(self):
    t=np.arange(15)*2000000
    u=np.repeat(t[:,None,None],16,1).repeat(6,2)
    y=tape(t,u,t[6:9],9)
    self.assertEqual(tuple(y[0,[0,5,12],0]),(8000000,6000000,12000000))
 def test_raw_edge(self):
    with self.assertRaises(ValueError):tape(np.array([0]),np.zeros((1,16,6)),np.array([0]),0)
 def test_phased(self):
    self.assertEqual(list(ticks(0,247,4,4,True)),[0,31,79,119])
 def test_off(self):
    self.assertEqual(list(ticks(0,247,4,4,False)),[0,39,79,119])
 def test_error(self):
    self.assertAlmostEqual(cost(np.ones(27)),1.)
    self.assertAlmostEqual(cost(np.ones(27)*2),2.25)
 def test_shape(self):
    with self.assertRaises(ValueError):cost(np.ones(26))
 def test_nan(self):
    with self.assertRaises(ValueError):cost(np.full(27,np.nan))
 def test_axis(self):
    self.assertEqual(len(set(variants())),75)
