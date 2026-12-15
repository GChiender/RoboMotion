import unittest
import numpy as np
from s2r_visibility import brake_clock as c

class Timing(unittest.TestCase):
    def shift(self ):
        at=1_100_000_000
        t=np.arange(1_000_000,at,2_000_000)
        x=np.arange(0,at,2_000_000)
        u=np.zeros((len(x),16,6))
        u[:,:,5]=60
        u[:,:,2]=5*((np.arange(len(x))//10)%2)[:,None]
        q=np.zeros((len(t),16,3))
        q[:,:,2]=u[np.maximum(0,x.searchsorted(t-4_000_000,'right')-1),:,2]
        q[:,12:,2]*=.5
        return t,x,u,q,at

    def test_shift_between_packets(self):
        lag=c.fit(*self.shift())[0]
        self.assertEqual(list(lag),[8]*16)

    def test_no_excitation(self):
        t,x,u,q,at=self.shift()
        est=c.fit(t,x,u*0,q*0,at)[0]
        self.assertEqual(list(est),[8]*4+[0]*8+[11]*4)

    def test_future(self):
        t,x,u,q,at=self.shift()
        with self.assertRaises(ValueError):
            c.fit(t,x,u,q,at-2_000_000)

    def test_gap(self):
        t,x,u,q,at=self.shift()
        with self.assertRaises(ValueError):
            c.fit(np.delete(t,[321,322]),x,u,np.delete(q,[321,322],axis=0),at)

    def test_axis_gain(self):
        _,_,u,q,_=self.shift()
        u[0,:,3]=5
        u[0,:,4]=7
        u[0,:,0]=3
        q[0,:,0]=2
        q[0,:,1]=.5
        expected=np.r_[np.full(12,1.5),np.full(4,.75)]
        np.testing.assert_array_equal(c.report(u[0],q[0]),expected)

    def test_time_phase(self):
        self.assertEqual(c.age(5_250_000),11)
        self.assertEqual(c.age(967_000),2)
        self.assertEqual(c.age(20_000),1)
        with self.assertRaises(ValueError):c.age(0)

    def test_partition(self):
        self.assertEqual([c.band(x)for x in (1,20,20.01,80,80.1,200)],['first']*2+['early']*2+['late']*2)
