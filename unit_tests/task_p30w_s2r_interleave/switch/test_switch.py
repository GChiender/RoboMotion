from unittest import TestCase
import numpy as np
from s2r_interleave.switch import yaw_rate

class Rotation(TestCase):
    def test_banked(self):
        q=np.array([[.5,0.,0.,np.sqrt(.75)]])
        rate=yaw_rate(q,np.array([[1.,0.,2.]]))
        self.assertAlmostEqual(rate[0],1.)

from s2r_interleave.switch import sides

class Wheels(TestCase):
    def test_sides(self):
        np.testing.assert_allclose(sides(np.array([[-2,5,0,3]])),[[-1,4,5]])

from s2r_interleave.switch import steps

class Turns(TestCase):
    def test_seam(self):
        t=np.array([10,1000000010,3000000010],np.int64)
        np.testing.assert_allclose(steps(t,np.array([1.,3.,-1.])),[0,2,2])

from s2r_interleave.switch import phases

class Segment(TestCase):
    def test_conserves_edges(self):
        v=phases(1,8000000001,[(10,3000000010),(4000000010,7500000010)])
        self.assertEqual([(a,b) for _,_,a,b in v],[(1,10),(10,2000000010),(2000000010,3000000010),
            (3000000010,3500000010),(3500000010,4000000010),(4000000010,6000000010),
            (6000000010,7500000010),(7500000010,8000000001)])

from s2r_interleave.switch import settled

class Hold(TestCase):
    def test_brief_zero(self):
        u=np.zeros((6,4,6))
        u[:,:,4]=5
        u[1,3,1]=1.
        u[3,0,4]=3
        self.assertEqual(settled(u),4)

    def test_missing(self):
        with self.assertRaises(ValueError):settled(np.zeros((9,4,6)))

    def test_allzero(self):
        u=np.zeros((2,4,6))
        u[:,:,4]=5.
        self.assertEqual(settled(u),0)

class Errors(TestCase):
    def test_quaternion(self):
        for q in ([0.,0.,0.,0.],[0.,1.,0.,1.]):
            with self.assertRaises(ValueError):yaw_rate([q],[[0,0,0]])

    def test_sides_reject(self):
        with self.assertRaises(ValueError):sides(np.zeros((3,2)))

    def test_gap(self):
        with self.assertRaises(ValueError):steps(np.array([1,1]),np.ones(2))

    def test_overlapping_windows(self):
        with self.assertRaises(ValueError):phases(0,6,[(1,4),(3,5)])

    def test_no_pause(self):
        self.assertEqual([k for _,k,_,_ in phases(1,10,[(1,5),(5,10)])],['first','first'])
