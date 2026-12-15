from unittest import TestCase
from types import SimpleNamespace
import numpy as np
from s2r_pivot.free import require
from s2r_response.params import BASE,GRID,rank,change,local_times

class Parameters(TestCase):
    def test_adjacent(self):
        t=np.array([10,20,30],dtype=np.int64)
        np.testing.assert_array_equal(local_times(t,np.array([11,20,21]),10),[0,1,1])
        for q in [9,41]:
            with self.assertRaises(ValueError):local_times(t,np.array([q]),10)

    def test_order(self):
        t=np.array([15,15,30])
        with self.assertRaises(ValueError):local_times(t,np.array([15]),10)

    def test_equal_weights(self):
        data=np.array([[[2.,10.]],[[3.,6.]]])
        self.assertEqual(rank(data),0)
        with self.assertRaises(ValueError):rank(np.zeros((1,1,2)))

    def test_gear_indices(self):
        self.assertEqual(len(set(GRID)),27)
        ix=np.arange(16)[::-1]
        m=SimpleNamespace(dof_armature=np.r_[np.zeros(12),[.59]*4],
            dof_frictionloss=np.r_[np.zeros(4),[4.5]*8,np.zeros(4)])
        change(m,ix,(.02,.004,2.25))
        np.testing.assert_array_equal(m.dof_armature[ix],[.59]*4+[.02]*8+[.004]*4)
        np.testing.assert_array_equal(m.dof_frictionloss[ix],[0]*4+[2.25]*8+[0]*4)
        with self.assertRaises(ValueError):change(m,ix,BASE)
