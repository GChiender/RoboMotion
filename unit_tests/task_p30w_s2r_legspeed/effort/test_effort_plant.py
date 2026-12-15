import unittest
import numpy as np
from s2r_legspeed.effort_plant import request,extra,portion,MS
class Check(unittest.TestCase):
    g=np.arange(20,30,dtype='i8')*MS
    t=np.arange(40,dtype='i8')*MS
    u=np.broadcast_to(np.arange(40)[:,None,None],(40,16,6)).copy()
    raw=np.full((10,16,6),-1.)
    def test_raw(self):
        np.testing.assert_array_equal(request('raw',self.g,self.t,self.u,self.raw),self.raw)
    def test_delay5(self):
        u=request('lag5',self.g,self.t,self.u,self.raw)
        np.testing.assert_array_equal(u[:,:12],self.u[15:25,:12])
        np.testing.assert_array_equal(u[:,12:],self.raw[:,12:])
    def test_factorial_delay(self):
        for key in ['lag5_soft','lag5_J03']:
            np.testing.assert_array_equal(request(key,self.g,self.t,self.u,self.raw)[:,:12],self.u[15:25,:12])
    def test_ignored(self):
        with self.assertRaises(ValueError):request('bad',self.g,self.t,self.u,self.raw)
    def test_actdyn(self):
        a=extra('pole1',np.full(16,10.),np.full(16,-1.))
        np.testing.assert_allclose(a[:12],10.-11.*np.exp(-.5))
        np.testing.assert_allclose(a[12:],10.)
    def test_actdyn_start(self):
        np.testing.assert_array_equal(extra('pole2',np.arange(16),None),np.arange(16))
    def test_parts(self):
        f=np.array([[2.,1.],[1.,-1.]])
        a=portion(f,np.array([1.,-1.]))
        self.assertAlmostEqual(a[0],.5)
        self.assertAlmostEqual(a[1],1.)
    def test_zero(self):
        with self.assertRaises(ValueError):portion(np.ones((2,3)),np.zeros(2))
