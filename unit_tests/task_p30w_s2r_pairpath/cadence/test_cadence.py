import unittest
import numpy as np
from s2r_pairpath.cadence import extract,mark,edge,streaks

class CadenceTest(unittest.TestCase):
    def sample(self,ms=(5,2.5,7.5,2.5,5),v=1.,gap=False):
        t=np.arange(len(ms)+1,dtype=np.int64)*5000000
        if gap:t[3:]+=5000000
        yaw=np.r_[0,np.cumsum(ms)]*.001*v
        imu=np.zeros((len(t),10))
        imu[:,8:10]=np.c_[np.sin(yaw/2),np.cos(yaw/2)]
        imu[1::2,8:10]*=-1
        imu[:,5]=v
        return t,imu
    def test_C1_antipodal(self):
        s=extract(*self.sample())
        np.testing.assert_allclose(s['eq'],[5,2.5,7.5,2.5,5])
        np.testing.assert_array_equal(s['flag'],[0,-1,1,-1,0])
    def test_C1_negative(self):
        s=extract(*self.sample(v=-1.))
        np.testing.assert_array_equal(s['flag'],[0,-1,1,-1,0])
    def test_C1_slow(self):
        s=extract(*self.sample(v=.15))
        self.assertFalse(s['flag'].any())
        self.assertEqual(streaks(s['slow']).sum(),1)
    def test_C1_invalid(self):
        t,x=self.sample()
        x[1,8:]=0
        with self.assertRaises(ValueError):extract(t,x)
    def test_C2_causal(self):
        t,x=self.sample()
        y=mark(extract(t,x))
        self.assertTrue(np.isnan(y[1]))
        np.testing.assert_allclose(y[[0,2,3,4]],1.)
        for n in range(2,len(t)):np.testing.assert_allclose(mark(extract(t[:n],x[:n])),y[:n-1])
    def test_C2_gap(self):
        y=mark(extract(*self.sample(gap=True)))
        self.assertTrue(np.isnan(y[1:4]).all())
    def test_C2_sign(self):
        s=extract(*self.sample())
        s['w'][2]*=-1
        self.assertTrue(np.isnan(mark(s)[2]))
    def test_C4_confirmation(self):
        self.assertEqual(edge(np.array([1.,1.,np.nan,.4,1.,1.,1.]),1),(4,6))
        self.assertIsNone(edge(np.array([1.,1.,1.]),-1))
    def test_C3_difference(self):
        from s2r_pairpath.cadence import turn_rate
        np.testing.assert_allclose(turn_rate(np.array([[2.,2.,2.,2.],[-3.,1.,-3.,1.]])),[0,4])
        with self.assertRaises(ValueError):turn_rate(np.zeros((2,3)))
    def test_C3_reconstruct(self):
        from s2r_pairpath.cadence import counter
        t,x=self.sample()
        # Body Z gyro at 1 rad/s. The first suspect 2.5-ms pose increment
        # is replaced by a gyro step over the actual 5-ms clock.
        q=counter(t,x,extract(t,x)['flag'])
        np.testing.assert_allclose(2*np.arctan2(q[:,2],q[:,3]),np.arange(len(t))*.005,atol=1e-10)
        for n in range(2,len(t)):
            z=counter(t[:n],x[:n],extract(t[:n],x[:n])['flag'])
            np.testing.assert_allclose(z,q[:n])
