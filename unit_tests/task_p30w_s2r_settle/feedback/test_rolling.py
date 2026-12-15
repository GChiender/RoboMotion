import unittest
import numpy as np
from s2r_settle import roll,loop
class Rolling(unittest.TestCase):
    def test_timing(self):
        age=loop.ages(dict.fromkeys(loop.FAMILIES,0),'stock')
        x=loop.schedule(np.array([1500000,11500000]),0,36,age)
        self.assertTrue({3,11,23,31}.issubset(x))
        self.assertEqual(roll.cutpoints([3,23],[0,8,11],36),[11,14,31,34])
    def test_no_last_drop(self):
        self.assertEqual(roll.cutpoints([3,23],[0,8,11],33),[11,14,31])
    def test_unsupported(self):
        for x in [2,9,-1,6.5]:
            with self.assertRaises(Exception):roll.spec(x)
    def test_rolling(self):
        self.assertEqual(roll.spec(6),(.7,.005,.9,100,.006,0.))
    def test_infer_anchor(self):
        q=np.array([13.,.1,-14.,.0123])
        tau=np.array([-.025,0.,.15,.2])
        np.testing.assert_allclose(roll.anchor(q,tau),[12.475,.1,-12.35,.2123])
    def test_reject_bad(self):
        with self.assertRaises(Exception):roll.anchor(np.zeros(4),np.full(4,np.nan))
