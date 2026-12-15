import unittest
import numpy as np
from s2r_dispatch import crouch


class TestPose(unittest.TestCase):
    def test_profile(self):
        q=np.array([0.,1.,2.])
        target=np.array([1.53,.9,2.])
        y=crouch.curve(q,target)
        self.assertEqual(y.shape,(1830,3))
        self.assertTrue(np.all(np.diff(y[:,0])>=0.))
        self.assertAlmostEqual(y[0,0],1.33333333333333e-9,places=14)
        self.assertTrue(np.array_equal(y[-1],target))
        self.assertTrue(np.all(y[:,2]==2.))
        self.assertLess(abs(np.diff(y,axis=0)).max()/.002,1.000001)

    def test_profile_domain(self):
        for bad in (2.01,np.inf,np.nan):
            with self.assertRaises(ValueError):crouch.curve(np.array([0.]),np.array([bad]))

    def test_real_clocks(self):
        cases=crouch.records()
        self.assertEqual(set(cases),{'B6','C184','D27','A2A3'})
        self.assertEqual(len(cases['A2A3'][1]),4)
        for w,phases in cases.values():
            self.assertEqual(len(set(w['joint_names'])),16)
            self.assertEqual(phases[0][0],'sit')
