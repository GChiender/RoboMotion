import unittest
import numpy as np
from s2r_continuum.yawcam import score,segment,windows

class Split(unittest.TestCase):
    def setUp(self):
        x,y=np.meshgrid(np.linspace(-.7,.7,8),np.linspace(-.4,.4,6))
        self.a=np.stack([x.ravel(),y.ravel(),np.ones(48)],axis=1)
        self.a/=np.linalg.norm(self.a,axis=1)[:,None]
        self.idx=np.arange(48)
        self.b=self.a+np.array([.2,0.,0.])[None,:]/np.linspace(1.,4.,48)[:,None]
        self.b/=np.linalg.norm(self.b,axis=1)[:,None]
    def test_pure_translation(self):
        self.assertLess(score(self.a,self.b,self.idx),.00001)
    def test_exact_rotation(self):
        self.assertLess(score(self.a,self.a,self.idx),.00001)
    def test_uneven(self):
        with self.assertRaises(ValueError):score(self.a,self.b,np.zeros(48,int))
    def test_empty(self):
        with self.assertRaises(ValueError):score(self.a[:0],self.b[:0],self.idx[:0])
    def test_mismatched(self):
        with self.assertRaises(ValueError):score(self.a,self.b,self.idx[1:])
    def test_directions_separate(self):
        colors=(self.idx%8+self.idx//8)%2
        b=np.where((colors==0)[:,None],self.b,self.a-(self.b-self.a))
        b/=np.linalg.norm(b,axis=1)[:,None]
        self.assertGreater(score(self.a,b,self.idx),1)
    def test_endpoints(self):
        origin=1797070583111445699
        t=np.array([origin+k for k in [0,2,4,6]],dtype=np.int64)
        x=np.array([[i] for i in [1.,2.,3.,4.]])
        np.testing.assert_allclose(segment(t,x,origin+1,origin+6,2),[[1.5],[2],[3],[4]])
    def test_gap_or_extrapolation(self):
        for a,b,g in [(1,5,2),(0,5,3),(1,6,3),(3,1,3),(2,2,3)]:
            with self.assertRaises(ValueError):segment(np.array([1,4,5]),np.eye(3),a,b,g)
    def test_window(self):
        self.assertEqual(windows([-110,-10,90,190,290,390]),[(1,2),(1,3),(1,4),(1,5),(2,4),(2,5)])
    def test_unsynced(self):
        for t in [[-10,90,190,190,390],[-110,-10,90,190],[1,2,3,4,5]]:
            with self.assertRaises(ValueError):windows(t)
