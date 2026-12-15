import unittest
import numpy as np
from s2r_response import drive_math as d

class Drive(unittest.TestCase):
    def test_known_channel(self):
        p=np.array([1.,-2,3,4])
        z=np.array([2.,0,1,-1])
        e=.5*p+.2*z
        g,h=d.fit(p,z,e)
        self.assertAlmostEqual(g,.5)
        self.assertAlmostEqual(h,.2)
        with self.assertRaises(ValueError):d.fit(p,2*p,e)
        with self.assertRaises(ValueError):d.fit(p,z,e*np.nan)

    def test_board_time(self):
        times=np.arange(8,dtype=np.int64)*2_000_000
        np.testing.assert_array_equal(d.index(times,np.array([7_000_000,8_999_999,9_000_000]),5_000_000),[1,1,2])
        for candidate,query in [(times,np.array([4_000_000])),(times[::-1],np.array([9_000_000])),
                              (times,np.array([25_000_000])),(np.array([0,4_000_001]),np.array([5_000_000]))]:
            with self.assertRaises(ValueError):d.index(candidate,query,5_000_000)
        with self.assertRaises(ValueError):d.index(times,np.array([3_000_000]),-1)

    def test_target(self):
        u=np.array([[0.,7.,1.,0.,3.,20.,1],[1.,-1.,-2.,4.,2.,10.,2]])
        p,z=d.components(u,np.array([-12.5,.5]),np.array([0.,1.]),np.array([1.,0.]))
        np.testing.assert_array_equal(p,[20.,-4.])
        np.testing.assert_array_equal(z,[3.,-2.])

    def test_still(self):
        v=np.zeros((62,16))
        v[:,3::4]=.03
        v[5,7]=.031
        v[:,12]=.05
        t=np.arange(len(v))*2_000_000
        q=d.still(t,v)
        self.assertEqual(np.flatnonzero(q).tolist(),list(range(56,62)))
        v[-1,12]=.051
        self.assertFalse(d.still(t,v)[-1])

class Sequence(unittest.TestCase):
    def test_fields(self):
        from s2r_response.drive_read import check
        state=np.zeros((2,16,8));state[:,:,5]=4096
        mit=np.zeros((2,16,7));mit[:,:,3:6]=[80,9,150]
        mit[:,3::4,3:6]=[0,3,60];mit[0,:,6]=199
        check(state,mit)
        with self.assertRaises(ValueError):check(state,mit[:,::-1])
        state[0,1,6]=1
        with self.assertRaises(ValueError):check(state,mit)
        state[0,1,6]=0
        mit[1,:,6]=1
        with self.assertRaises(ValueError):check(state,mit)

    def test_window(self):
        t=np.arange(1001)*d.MS
        kd=np.full((len(t),4),3.)
        kd[400:]=5.
        m=d.phase(t,kd,np.ones(len(t),bool))
        self.assertEqual(m['walk'].sum(),300)
        self.assertEqual(m['switch'].sum(),500)
        self.assertEqual(m['still'].sum(),201)
        kd[5,2]=5.
        with self.assertRaises(ValueError):d.phase(t,kd,np.ones(len(t),bool))

    def test_split(self):
        p=np.array([1.,0,0,1]);z=np.array([0.,1,0,1]);w=np.array([0.,0,1,1])
        np.testing.assert_allclose(d.fit(p,z,.99*p+3*z+.2*w,w),[.99,3.,.2])

class Duplicate(unittest.TestCase):
    def test_run_lengths(self):
        stream=np.zeros((13,2,3))
        stream[3:,0,2]=1.
        stream[4:,1,1]=.1
        stream[5:,1,0]=2.
        lengths=d.holds(stream)
        self.assertEqual(lengths[:6,0].tolist(),[1,2,3,1,2,3])
        self.assertEqual(lengths[:6,1].tolist(),[1,2,3,4,1,1])
        self.assertEqual(lengths[-1].tolist(),[7,7])
