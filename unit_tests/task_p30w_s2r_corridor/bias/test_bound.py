import unittest
import numpy as np
from s2r_corridor.bias_bound import bracket, project, witness
from s2r_corridor.bias_math import literal

class Bound(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-3180,12000,20)
        self.z=np.ones(len(self.t),bool)
        self.a=np.c_[np.zeros((len(self.t),2)),np.ones(len(self.t))*9.81]
        self.m=self.a[:,:2].copy()

    def test_flat(self):
        low,up,d,index=bracket(self.t,self.z,self.z,self.a,self.m)
        edge=np.rad2deg(np.arcsin(.020/(.4*9.81)))
        self.assertLessEqual(low,edge+1e-9)
        self.assertGreaterEqual(up,edge-1e-9)
        self.assertLess(up-low,1.e-6)

    def test_norm(self):
        self.m[self.t>6000,:]=[-.02,.02]
        v=np.array([-1,1])/np.sqrt(2)
        lo,hi,d,j=bracket(self.t,self.z,self.z,self.a,self.m)
        np.testing.assert_allclose(d,v)
        self.assertLess(hi,.14)
        self.assertEqual(literal(self.t,self.z,self.z,witness(self.t,self.a,self.m,hi+1e-6,d))[1],'inertial_motion')
        self.assertEqual(literal(self.t,self.z,self.z,witness(self.t,self.a,self.m,lo-1e-6,d))[1],None)

    def test_axis(self):
        d=np.array([1,0])
        self.a[:,0]=.1
        out=project(self.a,np.full(len(self.t),.1),d)
        np.testing.assert_allclose(out[:,0],9.81*np.sin(.1)+.1*np.cos(.1))
        np.testing.assert_allclose(out[:,1],0)

if __name__=='__main__':unittest.main()
