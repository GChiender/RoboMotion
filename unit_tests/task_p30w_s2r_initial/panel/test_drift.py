import unittest
import numpy as np
from s2r_initial import panel_hold as h

class Continuation(unittest.TestCase):
    def test_slow_drift(self):
        q=np.zeros((1501,13));q[:,3]=1.;q[:,0]=np.arange(1501)*.00004;q[:,7]=.002
        result=h.stats(q)
        self.assertTrue(result['still'])
        self.assertAlmostEqual(result['max_drift_mm'],60.)
        self.assertEqual(result['duration_ms'],30000)
        q[-1,12]=-.051
        self.assertFalse(h.stats(q)['still'])
