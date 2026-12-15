import unittest
import numpy as np
from s2r_rebound.audit import signals
class SensorClock(unittest.TestCase):
    def test_wait_for_source(self):
        _,available=signals(np.arange(-3100,-2899,100),0,'jitter',.6)
        self.assertEqual(available.tolist(),[False,True,True])
    def test_start_loss(self):
        _,available=signals(np.array([0,20,100,200]),100,'blind',-2.)
        self.assertEqual(available.tolist(),[True,False,False,False])
    def test_ramp(self):
        angle,_=signals(np.array([-1,0,500,1000,1799,1800]),0,'drift',-2.)
        np.testing.assert_allclose(np.rad2deg(angle),[0,0,-1,-2,-2,0])
