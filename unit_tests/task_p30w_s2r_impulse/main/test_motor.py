import math, unittest
import numpy as np
from s2r_impulse.motor import Filter,select,change,FIT,CANDIDATES

class Model(unittest.TestCase):
    def test_constant(self):
        x=np.arange(4.)
        for tau in (0,1,2,4,8):
            f=Filter(tau)
            for i in range(7):np.testing.assert_allclose(f.step(x),x)
    def test_impulse(self):
        f=Filter(2,True)
        v=np.array([0.,1.,-3.,2.])
        first=f.step(v)
        second=f.step(np.zeros(4))
        np.testing.assert_allclose(first,(1-4*(1-math.exp(-.25)))*v)
        np.testing.assert_allclose(second,4*(1-math.exp(-.25))**2*v)
    def test_area(self):
        f=Filter(8,True)
        area=sum(f.step(np.ones(4)) for _ in range(13))*.5
        np.testing.assert_allclose(area,np.full(4,6.5-8*(1-math.exp(-6.5/8))))
    def test_reject(self):
        for v in (-1,1.2,None):
            with self.assertRaises(ValueError):Filter(v)
    def test_freeze(self):
        u=np.arange(8*16*6).reshape((8,16,6))
        for arm,indices in [('without',[12]),('only',list(range(12))+[13,14,15]),('none',list(range(16)))]:
            v=change(u,3,12,arm)
            np.testing.assert_array_equal(v[:3],u[:3])
            for j in range(16):
                z=np.tile(u[2,j],(5,1)) if j in indices else u[3:,j]
                np.testing.assert_array_equal(v[3:,j],z)
    def test_scoped(self):
        for k,axis,arm in [(3,11,'none'),(0,12,'only'),(1,12,'wrong')]:
            with self.assertRaises(ValueError):change(np.zeros((3,16,6)),k,axis,arm)

class FitTest(unittest.TestCase):
    def setUp(self):
        self.x=[dict(clip=k,lag=d,tau=t,rmse=(abs(d-2)+abs(t-4) if k==FIT[0] else abs(d-4)+abs(t-1)),
                     events=10,samples=80) for k in FIT for d,t in CANDIDATES]
    def test_choose(self):self.assertEqual(select(self.x),((2,1),(2,0),(2,1)))
    def test_fit_set(self):
        for bad in [self.x[:-1],self.x+[self.x[1]],self.x[1:]+[dict(self.x[0],clip='D7')]]:
            with self.assertRaises(ValueError):select(bad)
    def test_denominator(self):
        self.x[0]['samples']=79
        with self.assertRaises(ValueError):select(self.x)
