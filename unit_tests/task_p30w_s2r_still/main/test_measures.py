from unittest import TestCase
import numpy as np
from s2r_still.measures import holds,residual
class Evidence(TestCase):
    def test_delivery_only(self):
        ob=np.zeros((8,20))
        ob[:,19]=1
        ob[1:7,7]=1
        ob[[0,2,5],14]=1
        ob[4,19]=0
        ob[6,18]=1
        np.testing.assert_array_equal(holds(ob),[0,0,1,1,0,1,0,0])
    def test_worst_and_net(self):
        q=np.zeros((17,2)); s=np.zeros(16);w=s.copy()
        s[:2]=.011;s[2:12]=.010;w[2:12]=.05;s[12]=.013;w[15]=.06
        q[13,0]=.0002;q[14,0]=.0001
        self.assertEqual(residual(q,s,w,0,15),dict(quiet_ms=40,after_peak=13.,spin_peak=0.,bins=1,shift_mm=0.,travel_mm=.4,max_mm=.2))
    def test_no_window(self):
        with self.assertRaises(ValueError):residual(np.zeros((10,2)),np.zeros(9),np.zeros(9),0,9)
