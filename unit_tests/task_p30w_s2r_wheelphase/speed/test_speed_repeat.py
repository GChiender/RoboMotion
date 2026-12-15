from s2r_wheelphase.speed_extra import repeats
import unittest,numpy as np
class Repeat(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(6,dtype='i8')*2_000_000
        self.q=np.ones((6,16))
        self.v=np.ones((6,16))
    def test_limit(self):
        np.testing.assert_equal(repeats(self.t,self.q,self.v,6_000_000)[:,0],[0,0,0,0,4,4])
    def test_change(self):
        self.v[2:,0]=2
        self.q[3:,1]=3
        np.testing.assert_equal(repeats(self.t,self.q,self.v,None)[:,0],[0,0,2,2,2,2])
        np.testing.assert_equal(repeats(self.t,self.q,self.v,None)[:,1],[0,0,0,3,3,3])
    def test_invalid(self):
        with self.assertRaises(ValueError):repeats(self.t[::-1],self.q,self.v,None)
    def test_bad(self):
        self.q[0,0]=np.nan
        with self.assertRaises(ValueError):repeats(self.t,self.q,self.v,None)
