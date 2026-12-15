import unittest
import numpy as np
from prior_phase import pick, stationary


class Selection(unittest.TestCase):
    def test_majority(self):
        good=np.zeros((11,12))
        bad=good.copy()
        bad[:6,-1]=.001
        self.assertEqual(pick([good,bad])['lag'],0)
        self.assertEqual(pick([bad,good])['lag'],1)
        self.assertIsNone(pick([bad,bad])['lag'])
        self.assertIsNone(pick([good,good])['lag'])
        self.assertIsNone(pick([good[:9],bad[:9]])['lag'])
        bad[0,1]=np.nan
        with self.assertRaises(ValueError):
            pick([bad,good])

    def test_closed_prefix(self):
        t=np.arange(75)*2_000_000
        u=np.zeros((len(t),16,7))
        u[:,:,3:6]=np.tile([[80,9,150]]*3+[[0,5,60]],(4,1))
        u[1:,:,0]=np.repeat(np.arange(8)+1,10)[:74,None]
        u[:,3::4,0]=0.
        u[:,:,6]=np.arange(len(t))[:,None]
        np.testing.assert_array_equal(stationary(t,u,150_000_000),np.arange(1,75,10))
        with self.assertRaises(ValueError):
            stationary(t,u,120_000_000)
        u[-1,11,1]=.2
        with self.assertRaises(ValueError):
            stationary(t,u,150_000_000)
