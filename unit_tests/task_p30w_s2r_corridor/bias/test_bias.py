import unittest
import numpy as np
from s2r_corridor.bias_math import replay, literal, tilt, classify, first80

class Bias(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-3180,1020,20)
        self.on=np.ones(len(self.t),bool)
        self.v=np.zeros((len(self.t),2))
        self.z=self.on.copy()

    def check(self, expected):
        for fn in (replay,literal):
            self.assertEqual(fn(self.t,self.on,self.z,self.v),expected)

    def test_latched(self):
        self.v[self.t>=0,0]=.051
        self.on[self.t>0]=False
        self.check((380,'inertial_motion'))
        self.z[self.t==200]=False
        self.check((None,None))

    def test_reset(self):
        self.v[self.t>=0,0]=.06
        self.z[self.t==200]=False
        self.check((600,'inertial_motion'))

    def test_offset(self):
        self.v[:,1]=.09
        self.check((None,None))
        self.v[:,0]=.09
        self.check((0,'imu_unready'))

    def test_count(self):
        self.on[self.t<-380]=False
        self.check((0,'imu_unready'))

    def test_strict(self):
        self.v[self.t>=0,0]=.05
        self.check((None,None))

    def test_tilt(self):
        v=np.c_[self.v,np.full(len(self.t),9.81)]
        self.v=tilt(v,1,np.where(self.t>0,-.3,0))
        self.assertTrue(self.v[-1,1]<-.05)
        self.check((400,'inertial_motion'))

    def test_first80(self):
        self.assertEqual(first80(np.array([[0,0],[.08,0],[.081,0]]),20),60)
        self.assertEqual(classify((0,'imu_unready'),2700,3500),'refused')
        self.assertEqual(classify((2700,'inertial_motion'),2700,3500),'premature')
        self.assertEqual(classify((3500,'inertial_motion'),2700,3500),'late')
        self.assertEqual(classify((None,None),2700,None),'miss')
        self.assertEqual(classify((3500,'inertial_motion'),None,None),'false')
        self.assertEqual(classify((None,None),None,None),'quiet')

if __name__=='__main__': unittest.main()
