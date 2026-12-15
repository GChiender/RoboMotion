import unittest
import numpy as np
from s2r_mapshift.sync_pose import R,residual,chain,attitude

class Pose(unittest.TestCase):
    def test_heading(self):
        a=R.from_euler('Z',[179,-179],degrees=True)
        b=R.from_euler('Z',[-179,179],degrees=True)
        z,u=residual(a,b)
        np.testing.assert_allclose(z,[-2,2])
        np.testing.assert_allclose(u,[2,2])
    def test_noncommutative(self):
        c=R.from_rotvec([[np.pi/2,0,0],[0,np.pi/2,0]])
        x=chain(c)
        np.testing.assert_allclose(x[-1],(c[0]*c[1]).as_matrix(),atol=1e-12)
        self.assertGreater(np.abs(x[-1]-(c[1]*c[0]).as_matrix()).max(),.9)
    def test_tilt(self):
        a=R.from_euler('ZYX',[[3,20,11],[60,22,12]],degrees=True)
        b=R.from_euler('ZYX',[[3,20,20],[58,22,11]],degrees=True)
        z,u=residual(a,b)
        np.testing.assert_allclose(z,[0,2],atol=1e-12)
        self.assertAlmostEqual(u[0],9.)
    def test_interpolation(self):
        t=np.array([0,5,10,15])*1000000+1797044563202091627
        q=R.from_euler('Z',[0,2,4,6],degrees=True).as_quat()
        q[1]*=-1
        r=attitude(t,q,np.array([t[0]+2500000]))
        self.assertAlmostEqual(r.as_rotvec(degrees=True)[0,2],1.)
    def test_reject(self):
        a=np.arange(3)*5000000;q=R.identity(3).as_quat()
        with self.assertRaises(ValueError):attitude(a,q,np.array([-1]))
        with self.assertRaises(ValueError):attitude(a,q*.9,np.array([2]))
