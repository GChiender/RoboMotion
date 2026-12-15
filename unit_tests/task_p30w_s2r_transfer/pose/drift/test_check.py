import unittest

import numpy as np

from s2r_transfer.pose_drift_check import normalize


class Audit(unittest.TestCase):
    def test_no_future(self):
        raw=np.zeros((6,7))
        raw[:,3]=1.
        raw[:,0]=[1.,2.,3.,4.,5.,6.]
        correct=normalize(raw,[2.,0.],{3:[3.,.01,0.]})
        np.testing.assert_allclose(correct[:,0],[2.,3.,4.,3.,4.,5.])
        np.testing.assert_allclose(correct[:,1],[0.,0.,0.,.01,.01,.01])
