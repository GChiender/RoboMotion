import unittest
import numpy as np
from s2r_coast import early_check as e
from s2r_recovery import stop_hold

class Lead(unittest.TestCase):
    def test_forecast(self):
        # 1 degree outward over .1 s, extrapolated turn 4 degrees at t+.3.
        h=np.deg2rad([0,.2,.4,.6,.8,1])
        self.assertIsNone(e.ordinary(h,0.))
        self.assertEqual(e.trigger(h,0.),5)
        self.assertEqual(e.trigger(h+np.pi,np.pi),5)
        self.assertEqual(e.trigger(-h,0.),5)
    def test_exclusions(self):
        self.assertIsNone(e.trigger(np.deg2rad([0,.2,.4,.6,.8]),0.))
        self.assertIsNone(e.trigger(np.deg2rad([0,.2,.4,.6,.8,1]),np.deg2rad(2)))
        self.assertIsNone(e.trigger(np.deg2rad([4,4,5,4,5,6]),0.))
    def test_first_contact(self):
        for v in [1.,3.,4.,6.,7.]:
            h=np.deg2rad(np.linspace(0.,v,21))
            ids=[i for i in range(5,len(h)) if stop_hold.imminent(h[0],0.,h[i],h[i-5])]
            j=e.ordinary(h,0.)
            if j is not None:ids.append(j)
            self.assertEqual(e.trigger(h,0.),min(ids,default=None))
