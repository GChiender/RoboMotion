from unittest import TestCase
import numpy as np
from s2r_isolation.coast import edges

class Segments(TestCase):
    def setUp(self):
        self.t=np.arange(6,dtype=np.int64)+17
        self.c=np.zeros((6,3))
        self.c[:,2]=[0,1,.1,0,-1,0]

    def test_cut_at_next(self):
        self.assertEqual(edges(self.t,self.c),[(1,3,4),(4,5,6)])

    def test_translation(self):
        self.c[3,1]=.01
        with self.assertRaises(ValueError):edges(self.t,self.c)

    def test_direct_reversal(self):
        self.c[2,2]=-.1
        with self.assertRaises(ValueError):edges(self.t,self.c)

    def test_missing_stop(self):
        with self.assertRaises(ValueError):edges(self.t[:-1],self.c[:-1])

from s2r_isolation.coast import releases

class Braking(TestCase):
    def setUp(self):
        self.u=np.zeros((8,16,7))
        self.u[:,:,4]=5
        self.u[:3,3::4,1]=1
        self.u[4,7,1]=1
        self.u[5,11,4]=4
        self.u[7,14,1]=1

    def test_last_break(self):
        self.assertEqual(releases(self.u),[3,5,6,3])

    def test_already_held(self):
        self.u[:,3,1]=0
        with self.assertRaises(ValueError):releases(self.u)

    def test_unfinished(self):
        self.u[-1,15,4]=4
        with self.assertRaises(ValueError):releases(self.u)

    def test_short(self):
        with self.assertRaises(ValueError):releases(self.u[:,:15])

from s2r_isolation.coast import angles, measure

class Attitude(TestCase):
    def setUp(self):
        self.t=np.arange(10,dtype=np.int64)*5_000_000
        self.x=np.zeros((10,10))
        self.x[:,5]=np.pi
        q=np.radians(177+np.arange(10)*.9)*.5
        self.x[:,8:]=np.c_[np.sin(q),np.cos(q)]
        self.a=angles(self.t,self.x)

    def test_seam(self):
        np.testing.assert_allclose(self.a[-1],[8.1,8.1],atol=1e-8)

    def test_no_oversample(self):
        i,j,d=measure(self.t,self.a,1,11_000_000,23_000_000)
        self.assertEqual((i,j),(1,3))
        np.testing.assert_allclose(d,[1.8,1.8],atol=1e-8)

    def test_next_action(self):
        with self.assertRaises(ValueError):measure(self.t,self.a,1,11_000_000,15_000_000)

    def test_window_gap(self):
        self.t[2:]+=20_000_000
        with self.assertRaises(ValueError):measure(self.t,self.a,1,33_000_000,45_000_000)

class Gain(TestCase):
    def test_zero_velocity_under_position_gain_not_released(self):
        u=np.zeros((6,16,7))
        u[:,:,4]=5
        u[:2,3::4,1]=1.
        u[3,15,3]=7.
        self.assertEqual(releases(u),[2,2,2,4])

from s2r_isolation.coast import reverse

class Reversal(TestCase):
    def test_require_elapsed_time(self):
        t=np.array([0,5,10,15,19,24,29,34,39,44,50])*1_000_000
        w=np.full(len(t),-.05)
        w[5]=.02
        self.assertEqual(reverse(t,w),6)

    def test_no_reverse(self):
        t=np.arange(8,dtype=np.int64)*5_000_000
        self.assertIsNone(reverse(t,np.full(len(t),-.01)))

    def test_not_across_gap(self):
        t=np.array([0,5,10,23,28,33])*1_000_000
        self.assertIsNone(reverse(t,np.full(len(t),-.07)))
