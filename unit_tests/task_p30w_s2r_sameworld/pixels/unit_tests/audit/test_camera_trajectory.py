import unittest
import numpy as np
from s2r_sameworld.pixels_pose import compare, track

class PhysicalPose(unittest.TestCase):
    def setUp(self):
        self.pose=np.tile([1.,2.,3.,1.,0.,0.,0.],(20,1))
        self.obs=np.zeros((20,20))
        self.obs[:,0]=np.arange(20)*20
        self.obs[:,2:4]=self.pose[:,:2]
        self.gyro=np.zeros((20,5))
        self.gyro[:,0]=self.obs[:,0]
        self.gyro[:,1]=self.obs[:,0]-5
        self.pairs=np.array([[7,0,0,0,80000000,0],[8,99990000,100000000,0,160000000,0]])
        self.g=np.array([[80,6,0,1.,2.,0.],[160,7,100,1.,2.,0.]])

    def test_planar_observation(self):
        self.obs[-1,2:6] += [4.99e-7,0.,4.99e-6,4.99e-6]
        self.assertEqual(compare(self.pose,self.obs,self.gyro)['ticks'],20)
        self.pose[17,1]+=.0001
        with self.assertRaises(ValueError): compare(self.pose,self.obs,self.gyro)

    def test_independent_gyro_time(self):
        for cell in [(3,1),(0,4)]:
            bad=self.gyro.copy()
            bad[cell]+=1.
            with self.assertRaises(ValueError): compare(self.pose,self.obs,bad)

    def test_quaternion(self):
        self.pose[5,3:7]=[0.,0.,0.,1.]
        self.obs[5,4]=-np.pi
        self.assertEqual(compare(self.pose,self.obs,self.gyro)['ticks'],20)
        self.pose[7,3]=0.
        with self.assertRaises(ValueError): compare(self.pose,self.obs,self.gyro)

    def test_receiver(self):
        self.assertEqual(track(self.obs,self.g,self.pairs),2)
        for i in range(6):
            bad=self.g.copy()
            bad[-1,i]+=1.
            with self.assertRaises(ValueError): track(self.obs,bad,self.pairs)
        with self.assertRaises(ValueError): track(self.obs,self.g[:-1],self.pairs)
