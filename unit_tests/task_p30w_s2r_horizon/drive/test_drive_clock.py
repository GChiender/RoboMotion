import unittest
import numpy as np
from s2r_horizon import drive_clock as a


class Clock(unittest.TestCase):
    def test_zero(self):
        self.assertIsNone(a.peak([0]*7))
    def test_boundary(self):
        self.assertEqual(a.peak([.3,0,0,0,0,0,0]),0)
    def test_separate(self):
        self.assertIsNone(a.peak([.5,.4,0,0,0,0,0]))
    def test_distinct(self):
        self.assertEqual(a.peak([0,0,.3999,.5,0,0,0]),3)
    def test_nan(self):
        with self.assertRaises(ValueError):a.peak([np.nan]*7)
    def test_impulse(self):
        x=np.array([[0,1],[1,1],[2,1],[3,1],[2,3.]])
        y=np.zeros((5,7,2))
        y[:,3]=x*.8
        y[:,1,1]=x[:,0]*1.2
        s=a.response(x,y,True)
        np.testing.assert_allclose(s[3],.8)
        np.testing.assert_allclose(s[1],0,atol=1e-10)
        self.assertGreater(a.response(x,y)[1,1],.5)
    def test_unexcited(self):
        with self.assertRaises(ValueError):a.response(np.zeros((6,2)),np.ones((6,7,2)))
    def test_same(self):
        with self.assertRaises(ValueError):a.response(np.ones((9,2)),np.ones((9,7,2)),True)
    def test_no_premature(self):
        t=np.arange(15)*2000000
        k=a.support(t,np.array([4000000,4000001]))
        self.assertEqual(k[:,1].tolist(),[2,3])
    def test_hole(self):
        t=np.arange(15)*2000000
        t[5:]+=2000001
        with self.assertRaises(ValueError):a.support(t,np.array([4000000]))
    def test_start(self):
        with self.assertRaises(ValueError):a.support(np.arange(15),np.array([0]))
    def test_short(self):
        with self.assertRaises(ValueError):a.support(np.arange(15),np.array([10]))

def fixture():
    t=np.arange(50,dtype=np.int64)*2000000
    u=np.zeros((50,16,6))
    u[:,:,3]=80;u[:,:,5]=110
    x=np.zeros((50,16,7))
    x[:,:,5]=4096
    for j in (10,20,30,40):
        u[j:,:,0]+=.01
        x[j+3:,:,2]+=.8
    return dict(state_board_ns=t,target_board_ns=t,state=x,target=u)


class Cases(unittest.TestCase):
    def check(self,d):
        return a.extract(d,np.arange(16),10000000,81000000)
    def test_no_partial(self):
        v=self.check(fixture())
        self.assertEqual(v['edges'].tolist(),[20000000,40000000,60000000])
        self.assertEqual(a.peak(a.response(v['delta'],v['y'])[:,0]),3)
    def test_health(self):
        d=fixture()
        d['state'][10,2,5]=0
        with self.assertRaises(ValueError):self.check(d)
    def test_gain(self):
        d=fixture()
        d['target'][20,3,4]=3
        with self.assertRaises(ValueError):self.check(d)
    def test_clipping(self):
        d=fixture()
        d['state'][9,4,0]=10
        with self.assertRaises(ValueError):self.check(d)
