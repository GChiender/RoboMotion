import unittest
import numpy as np
from s2r_contact.policy_parts import shapley, align, timed_hits


class Parts(unittest.TestCase):
    def test_interaction(self):
        value=np.array([4*(m&1)+2*bool(m&2)+6*((m&3)==3)+5 for m in range(16)])
        np.testing.assert_allclose(shapley(value),[7,5,0,0])

    def test_no_virtual_final(self):
        f=np.array([0.,1.,2.,3.])*1e7
        ev=np.array([.99,1.99,2.99])*1e7
        r=align(f,ev)
        np.testing.assert_array_equal(r,[1,2,3])
        with self.assertRaises(ValueError):
            align(f,np.array([1.1,3.9])*1e7)

    def test_counterexample(self):
        f=np.arange(7)*10*10**6
        obs=np.array([2,4])*10*10**6
        hits=timed_hits(f,np.array([0,0,1,0,0,1,0],bool),obs)
        self.assertEqual(hits,(1,1,1))
