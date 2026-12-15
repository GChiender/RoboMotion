import unittest
import numpy as np
from s2r_coast.load_math import drive,equilibrium,index,pieces,projection


class Checks(unittest.TestCase):
    def test_force_balance(self):
        j=np.r_[np.eye(6,12),np.eye(12)]
        b=np.r_[np.arange(6),np.arange(12)+100.]
        np.testing.assert_allclose(equilibrium(j,b),np.r_[np.arange(6),106.+np.arange(6)])
        with self.assertRaises(ValueError):equilibrium(j*0,b)

    def test_pd_order_and_limit(self):
        u=np.array([[2.,1.,.5,2.,1.,6.],[0.,2.,-1.,0.,3.,2.]])
        got=drive(u,np.array([1.,3.]),np.array([.5,1.]),np.array([2.5,6.]))
        np.testing.assert_allclose(got,[2.5,2.])
        u[1,3]=-1.
        with self.assertRaises(ValueError):drive(u,np.ones(2),np.ones(2),np.ones(2))

    def test_parts_close(self):
        total,state,clock,residue=pieces(np.array([2]),np.array([0]),np.array([1]),np.array([4]))
        self.assertEqual(tuple(int(s[0]) for s in (total,state,clock,residue)),(2,1,-3,4))
        np.testing.assert_allclose(total,state+clock+residue)

    def test_not_future(self):
        t=np.array([0,2,4,6,8])*1000000
        np.testing.assert_array_equal(index(t,np.array([4,5])*1000000,np.array([0,4])),[[2,1],[2,1]])
        with self.assertRaises(ValueError):index(t,np.array([500]),np.array([2]))
        with self.assertRaises(ValueError):index(t,np.array([500]),np.array([-2]))
        with self.assertRaises(ValueError):index(np.array([0,2,9])*1000000,np.array([7])*1000000,np.array([0]))

    def test_pose_preserves_height_changes(self):
        j=np.eye(4)
        dx,dz=projection(j,np.array([0.,1.,2.,3.]))
        np.testing.assert_allclose(dx+dz,np.arange(4),atol=1e-10)
        self.assertAlmostEqual(dx.sum(),0.)
        self.assertAlmostEqual(dz,1.5)

    def test_bias_is_observation_only(self):
        from s2r_coast.load_math import observed
        q=np.arange(16,dtype=float)
        shifted=q.copy()
        shifted[:12]+=.015
        np.testing.assert_allclose(observed(shifted,shifted-q),q)
        np.testing.assert_allclose(observed(shifted+.1,shifted-q),q+.1)
        with self.assertRaises(ValueError):observed(shifted,np.ones(16)*.01)

    def test_inconsistent_wrench(self):
        with self.assertRaises(ValueError):equilibrium(np.r_[np.eye(6,12),np.zeros((12,12))],np.ones(18))

    def test_strict_cadence(self):
        t=np.arange(0,10)*2000000
        stamps=np.array([4000000,6000000])
        got=index(t,stamps,np.array([0,4,1]))
        np.testing.assert_array_equal(got,[[2,1,1],[3,2,2]])

    def test_fixed_is_preceding(self):
        from s2r_coast.load_math import fixed
        x=np.r_[np.ones(12)*.012,np.zeros(4)]
        names=tuple(range(16))
        np.testing.assert_array_equal(fixed((500,names,x),900,names),x)
        for t,axis in [(500,names),(499,names),(501,names[::-1])]:
            with self.assertRaises(ValueError):fixed((500,names,x),t,axis)
