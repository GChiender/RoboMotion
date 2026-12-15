import unittest,numpy as np
from s2r_firstdiv.local import forked
class Fork(unittest.TestCase):
    def setUp(self):
        self.at=np.arange(0,15_000_000,500000,dtype='i8')
        self.t=np.arange(-7200000,16000000,2000000,dtype='i8')
        self.u=np.ones((len(self.t),16,6))
        self.u[self.t>=0]=9
        self.st=np.array([-8500000,1500000,11500000,21500000])
        self.y=np.full((4,16,6),3.)
    def call(self):return forked(0,self.at,self.t,self.u,self.st,self.y)
    def test_future_cannot_change_hip_or_leg(self):
        y=self.call()
        self.u[self.t>=0]=-17
        np.testing.assert_array_equal(y,self.call())
    def test_delayed_hip(self):
        v=self.call()
        self.assertTrue(np.all(v[:11,:4]==1))
        self.assertTrue(np.all(v[11:,:4]==3))
        self.assertTrue(np.all(v[:3,4:]==1))
        self.assertTrue(np.all(v[3:,4:]==3))
    def test_no_future_needed(self):
        i=self.t.searchsorted(0)
        self.assertEqual(self.call().shape,(30,16,6))
        self.t,self.u=self.t[:i],self.u[:i]
        self.assertEqual(self.call().shape,(30,16,6))
