from unittest import TestCase
import numpy as np
from s2r_split.link import difference

class Peer(TestCase):
    def test_unequal_direction(self):
        self.assertEqual(difference(3,5,12,10),(-5,-3))

    def test_2775(self):
        self.assertEqual(difference(3001172435430,3001181635472,12841805499645,12841859145219),
                         (43914387,44987407))

    def test_same_clock(self):
        self.assertEqual(difference(11,30,80,81,0),(-18,-18))

    def test_invalid_rate(self):
        with self.assertRaises(ValueError):difference(1,2,3,4,1000000)

from s2r_split.link import bound

class Witness(TestCase):
    def test_mono_witness_can_follow_dequeue(self):
        q=np.array([100,110,121,160])
        h=np.array([920,928,930,940])
        self.assertEqual(bound(q,h,103,935,0),(23,2))

    def test_no_future(self):
        q=np.array([100,120,145])
        h=np.array([900,910,912])
        self.assertEqual(bound(q,h,115,905),(0,None))

    def test_cut_rate(self):
        q=np.array([100,220])
        h=np.array([905,1090])
        self.assertEqual(bound(q,h,121,1006),(79,0))

    def test_unobserved(self):
        q=np.array([100,220])
        h=np.array([905,1090])
        self.assertEqual(bound(q,h,1,1006),(None,None))
        self.assertEqual(bound(q,h,500,1300),(None,None))

from s2r_split.link import projection

class CommonOrigin(TestCase):
    def test_inverted_arrival(self):
        f=dict(v=50,q=60,h=100,s=76)
        r=dict(v=53,q=65,h=95,s=80)
        self.assertEqual(projection(f,r),(14,4))

    def test_limiting_camera(self):
        f=dict(v=50,q=60,h=100,s=76)
        r=dict(v=54,q=65,h=101,s=74)
        self.assertEqual(projection(f,r),(16,12))

    def test_identical_computer_gaps(self):
        f=dict(v=50,q=60,h=100,s=76)
        r=dict(v=54,q=65,h=103,s=79)
        a,b=projection(f,r)
        self.assertEqual(65+b-60-a,3)

from s2r_split.link import shift

class Legacy(TestCase):
    def test_not_yet_arrived(self):
        a=np.array([19,25,40])
        b=np.array([60,64,65])
        self.assertEqual(shift(a,b,40,64),39)

    def test_not_yet_produced(self):
        a=np.array([19,25,40])
        b=np.array([60,64,65])
        self.assertEqual(shift(a,b,23,91),41)

    def test_no_history(self):
        a=np.array([19,25,40])
        b=np.array([60,64,65])
        self.assertIsNone(shift(a,b,2500_000_000,2500_000_020))

from s2r_split.link import pause

class Quiet(TestCase):
    def test_boundary_clipping(self):
        self.assertEqual(pause(np.array([10,14,21,30,43]),13,25),(2,14,21))

    def test_silent(self):
        self.assertEqual(pause(np.array([10,33]),13,25),(0,13,25))

    def test_excludes_both_endpoints(self):
        self.assertEqual(pause(np.array([10,13,25,33]),13,25),(0,13,25))

    def test_outside_record(self):
        self.assertEqual(pause(np.array([21,33]),13,25),(None,None,None))
