import numpy as np
import unittest
from s2r_contactbias.level import transform,restore,solve
from s2r_wheelphase.fusion import increment
class Kinematics(unittest.TestCase):
    def setUp(self):
        self.a=np.array([.015,-.012])
        self.m=np.zeros((25,10))
        self.m[:,[0,1,2,3,4,5,8,9]]=[2.,3.,9.,.12,-.2,.9,.6,.8]
    def test_world_acceleration(self):
        t=np.arange(25,dtype=np.int64)*5000000
        np.testing.assert_allclose(increment(t,self.m),increment(t,transform(self.m,self.a)),atol=1e-14)
    def test_roundtrip(self):
        c=transform(self.m,self.a)
        x=np.zeros((25,42))
        x[:,3:7]=c[:,[9,6,7,8]]
        x[:,7:10]=c[:,3:6]
        x[:,18:22]=np.arange(4)*.01
        y=restore(x,self.a,np.arange(4)*.01)
        np.testing.assert_allclose(y[:,3:7],self.m[:,[9,6,7,8]],atol=1e-14)
        np.testing.assert_allclose(y[:,7:10],self.m[:,3:6],atol=1e-14)
        self.assertFalse(y[:,18:22].any())
    def test_identity(self):
        np.testing.assert_array_equal(transform(self.m,np.zeros(2)),self.m)
    def test_limits(self):
        for v in [np.array([.05,.05]),np.array([np.nan,0.])]:
            with self.assertRaises(ValueError):transform(self.m,v)
        with self.assertRaises(ValueError):solve(lambda a:np.ones(4),2)
        with self.assertRaises(ValueError):solve(lambda a:np.ones(4)+a+.3*np.arange(4),4)
    def test_minimum_norm(self):
        np.testing.assert_allclose(solve(lambda a:4+np.arange(4)*.01+a,4),[.015,.005,-.005,-.015],atol=1.e-10)
    def test_roll_pitch(self):
        A=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])
        np.testing.assert_allclose(solve(lambda a:.5+A@(a-self.a),2),self.a)
