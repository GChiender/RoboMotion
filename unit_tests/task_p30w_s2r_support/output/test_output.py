import unittest
import numpy as np
from s2r_support.output import latch

class TestOutput(unittest.TestCase):
    def test_timestamp_uses_only_previous(self):
        self.assertEqual(latch(np.array([2,10,14]),np.array([2,9,10,12]),10).tolist(),[0,0,1,1])

    def test_no_future_and_no_wrap(self):
        with self.assertRaises(ValueError):
            latch(np.array([2,5]),np.array([0]),4)
        with self.assertRaises(ValueError):
            latch(np.array([2,5]),np.array([9]),4)

    def test_monotone(self):
        with self.assertRaises(ValueError):
            latch(np.array([2,2,5]),np.array([3]),10)

    def test_prefix_independent(self):
        from s2r_support.output import render
        t=np.arange(100,dtype=np.int64)*2000000
        rng=np.random.default_rng(1)
        state=rng.normal(size=(100,16,2))
        mit=rng.normal(size=(100,16,6))
        mit[:,:,5]=200.
        config=dict(prior={k:dict(gp=1.,hp=.4,jp=.2) for k in ('leg','wheel')},
                    history={k:[1.,.4,.2,0.,0.,0.,0.,0.] for k in ('leg','wheel')})
        a=render(state,t,mit,t,config)
        self.assertEqual(a['history'].shape,(36,16))
        state[84:]*=-1
        mit[84:,:,:3]*=-1
        b=render(state,t,mit,t,config)
        for key in a:
            np.testing.assert_array_equal(a[key][:20],b[key][:20])
        self.assertFalse(np.array_equal(a['history'],b['history']))
