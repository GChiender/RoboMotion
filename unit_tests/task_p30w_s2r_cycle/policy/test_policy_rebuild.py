import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'Tools/p30w_motion'))
from s2r_cycle.policy_rebuild import prior, profile, ticks


class TestPolicy(unittest.TestCase):
    def test_causal(self):
        np.testing.assert_array_equal(prior(np.array([1,2,5,8]),np.array([5,8]),1,6),[0,1])

    def test_missing(self):
        for arr in [[0,1],[1,1,3],[1,0,3],[3,4,7]]:
            with self.assertRaises(ValueError):
                prior(np.array(arr),np.array([4]),1,2)

    def test_profile(self):
        u=np.r_[np.full(50,1.),np.zeros(50)]
        y=profile(u)
        self.assertEqual(np.shape(y),(100,))
        np.testing.assert_allclose(y[[0,9,49,50,99]],[.0015,.15,1.3,1.2985,0],atol=1e-9)
        np.testing.assert_allclose(profile(-u),-y,atol=1e-9)
        np.testing.assert_allclose(profile(u[:25]),y[:25])

    def test_ticks(self):
        q=np.zeros((31,16,7))
        q[:,:,6]=np.arange(183,214)[:,None]%200
        q[4:,3,2]=.05  # wheel holding effort is not a change of active target
        q[2:,0,0]=1
        q[12:,0,0]=2
        q[17:,3,1]=3
        q[27:,4,0]=4
        np.testing.assert_array_equal(ticks(q),[2,12,17,27])

    def test_heart(self):
        q=np.zeros((31,16,7))
        with self.assertRaises(ValueError):
            ticks(q)

if __name__=='__main__':
    unittest.main()
