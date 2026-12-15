import unittest
import numpy as np
from s2r_contactbias.geometry_math import center,edge,quiet,project,pair
class Tests(unittest.TestCase):
    def setUp(self):
        self.c=np.array([[0.,0.,2.]]*4)
        self.a=np.eye(3)[[0,1,2,0]]
        self.z=np.eye(3)[2]
        self.n=np.array([.6,0,.8])
        self.i=np.tile([0.,0.,9.81,0.,0.,0.,0.,0.,0.,1.],(120,1))
        self.t=np.arange(120)*5000000
        self.j=np.arange(300)*2000000
        self.v=np.zeros((300,16))
    def check(self):
        self.assertFalse(quiet(self.t,self.i,self.j,self.v,0,600000000))
    def test_origin(self):
        np.testing.assert_allclose(center(np.arange(4)+99),np.arange(4)-1.5)
    def test_edge(self):
        np.testing.assert_allclose(edge(self.c,self.a,self.z),center(np.array([0,0,.0855,0.])))
    def test_rotation(self):
        np.testing.assert_allclose(project(self.z,self.n)@self.z,self.n)
    def test_world(self):
        r=np.diag([-1.,-1.,1.])
        np.testing.assert_allclose(pair(np.eye(3),r,self.n),[-.6,0,.8])
    def test_fast(self):
        self.v[3,14]=-.05
        self.check()
    def test_gap(self):
        self.j[3]+=3000000
        self.check()
    def test_gyro(self):
        self.i[2,3]=.03
        self.check()
    def test_accel(self):
        self.i[:,2]=0
        self.check()
    def test_drop(self):
        self.t=self.t[4:]
        self.i=self.i[4:]
        self.check()
    def test_start(self):
        self.j+=5000000
        self.check()
    def test_nan(self):
        self.i[0,5]=np.nan
        self.check()
