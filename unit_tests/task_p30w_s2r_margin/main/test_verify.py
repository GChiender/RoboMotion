import unittest
import numpy as np
from s2r_margin import control,common,compare,reserve,verify
class Rebuild(unittest.TestCase):
    def test_independent(self):
        v=np.random.default_rng(6).normal(size=(211,4))*.3
        v+=np.array([.03,.09,.01,.1])
        x=np.zeros((211,20));x[:,4]=.1*np.sin(np.arange(211)*.017)
        x[:,2]=np.linspace(0,.05,211)
        for mode in ['both','roll','yaw','common','late']:
            with self.subTest(mode=mode):
                cls=reserve.Reserve if mode=='late' else common.Straight if mode=='common' else control.controller(mode)
                a=cls('ramp')
                cmd=np.zeros((16,6));cmd[-4:,4:]=[12,60]
                u=[]
                for j,row in enumerate(v):
                    if mode in ('late','common'):a.observe(*x[j,2:5],[.01,.01],0.)
                    u.append(a.apply(np.zeros(3),np.full(4,-12.5),row,cmd)[-4:,2])
                self.assertGreater(np.max(np.abs(u)),0.)
                np.testing.assert_allclose(u,verify.target(mode,v,x,np.array([.01,.01]),0.),atol=1e-11,rtol=0)
    def test_noncausal(self):
        obs=np.zeros((201,20))
        a=np.random.default_rng(42).normal(size=(201,4))
        for mode in ['late','both','common','roll','yaw']:
            for k in [5,64,200]:
                np.testing.assert_allclose(verify.target(mode,a,obs,[0,0],0.)[:k],
                    verify.target(mode,a[:k],obs[:k],[0,0],0.),rtol=0,atol=1e-12)
    def test_missing(self):
        with self.assertRaises(ValueError):compare.summary('both','sr9',{},dict(P04={}))
        with self.assertRaises(ValueError):control.controller('fake')
