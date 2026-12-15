import unittest
import numpy as np
from s2r_transfer import gravity as g
from s2r_transfer.identify import rotation
class Gravity(unittest.TestCase):
    def test_round_trip(self):
        self.assertTrue(callable(g.sensor))
        M=rotation(.63,1.2)
        imu=np.array([0,0,9.8,.1,.2,.3,0.,0.,0.,1.])
        ref=imu.copy()
        init=dict(q=np.arange(16.),dq=np.zeros(16),imu=imu)
        body=g.initial(init,M)
        self.assertLess(body['imu'][7],0)
        self.assertGreater(body['imu'][5],0)
        signal=dict(gyro=body['imu'][None,3:6],quat_xyzw=body['imu'][None,6:10])
        values=g.sensor(signal,M)
        np.testing.assert_allclose(values['gyro'][0],ref[3:6],atol=1.e-13)
        np.testing.assert_allclose(values['quat_xyzw'][0],ref[6:10],atol=1.e-13)
        np.testing.assert_array_equal(ref,imu)
        with self.assertRaises(ValueError):g.initial(init,np.diag([1,1,-1]))
    def test_window(self):
        self.assertTrue(callable(g.select))
        z=np.arange(0,1000000000,2000000,dtype=np.int64)
        k=g.select(z,z+15000000,900000000,4)
        self.assertEqual(z[k][0],300000000)
        self.assertEqual(z[k][-1],848000000)
        with self.assertRaises(ValueError):g.select(z,z+15000000,180000000,4)
        with self.assertRaises(ValueError):g.select(np.delete(z,[302,303]),np.delete(z+15000000,[302,303]),900000000,4)
