import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from s2r_unseen import optic_math as motion

class Timing(unittest.TestCase):
    def test_noncommuting(self):
        t=np.array([0.,5.,10.])
        w=np.array([[40.,0,0],[0,0,0],[0,40.,0]])
        r=Rotation.from_rotvec([.1,0,0])*Rotation.from_rotvec([0,.1,0])
        q=motion.rotation(t,w,np.array([0.]),np.array([10.]))
        self.assertLess(np.linalg.norm(q[0]-r.as_rotvec(degrees=True)),1e-9)

    def test_partial_linear(self):
        t=np.array([0.,5.,10.])
        w=np.zeros((3,3));w[:,2]=t
        y=motion.rotation(t,w,np.array([1.,4.,5.]),np.array([9.,6.,10.]))
        np.testing.assert_allclose(y[:,2],np.degrees([.04,.01,.0375]),atol=1.e-9)

    def test_constant(self):
        t=np.array([0.,4.,9.])
        w=np.tile([1.,2.,3.],(3,1))
        np.testing.assert_allclose(motion.rotation(t,w,np.array([2.]),np.array([5.]),4),
                                   np.degrees([[.003,.006,.009]]),atol=1e-9)

    def test_invalid(self):
        for t,a,b in [([0,3,10],0,9),([0,2,1],0,1),([1,2,3],0,1),([0,1,2],1,1),([0,1,2],1,4)]:
            with self.assertRaises(ValueError):
                motion.rotation(np.array(t),np.zeros((3,3)),np.array([a]),np.array([b]))

    def test_robust_lag(self):
        d=np.tile(abs(motion.GRID-7)*.1,(30,1))
        d[0]=abs(motion.GRID-40)*1.0
        out=motion.estimate(d,np.arange(30)//3)
        self.assertEqual(out['lag'],7)
        self.assertEqual(out['blocks'],10)

    def test_no_excitation(self):
        self.assertIsNone(motion.estimate(np.ones((12,61)),np.arange(12))['lag'])

    def test_geodesic_wrap(self):
        d=motion.geodesic(np.array([[0.,0.,179.]]),np.array([[[0.,0.,-179.]]]))
        self.assertAlmostEqual(d[0,0],2.)

    def test_blocks(self):
        d=np.tile(abs(motion.GRID+4)*.1,(20,1))
        single=motion.estimate(d,np.arange(20))
        paired=motion.estimate(np.repeat(d,2,axis=0),np.repeat(np.arange(20),2))
        self.assertEqual(single['lag'],-4)
        self.assertEqual(single['lo'],paired['lo'])
        self.assertEqual(single['hi'],paired['hi'])
        self.assertEqual(single['blocks'],paired['blocks'])
        with self.assertRaises(ValueError):motion.estimate(d,np.arange(19))
        with self.assertRaises(ValueError):motion.estimate(d*np.nan,np.arange(20))
        with self.assertRaises(ValueError):motion.estimate(d,np.arange(20),'unknown')

    def test_slerp_support(self):
        t=np.array([0,10,30,40])*1_000_000
        q=Rotation.from_rotvec(np.c_[np.zeros((4,2)),[0,10,30,40]],degrees=True).as_quat()
        a=np.array([-2,0,5,30,35])*1_000_000
        b=np.array([5,10,35,40,45])*1_000_000
        x=motion.supported(t,q,a,b,10_000_000)
        np.testing.assert_allclose(x[:,2],[np.nan,10,np.nan,10,np.nan])
