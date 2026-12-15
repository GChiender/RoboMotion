import unittest
from s2r_continuum.delay import profile
class Deadline(unittest.TestCase):
    def setUp(self):
        self.rx=[183877304970,183907304970]
        self.v=[66268378,71000000]
    def test_exact(self):
        self.assertEqual(profile('edge',self.rx,self.v),[122695030,71000000])
    def test_late(self):
        self.assertEqual(profile('over',self.rx,self.v),[122695031,71000000])
    def test_unchanged(self):self.assertEqual(profile('fresh',self.rx,self.v),self.v)
    def test_early(self):
        with self.assertRaises(ValueError):profile('edge',self.rx,[122695033,10])
    def test_bad_profile(self):
        with self.assertRaises(ValueError):profile('native',self.rx,self.v)
    def test_reversed(self):
        with self.assertRaises(ValueError):profile('fresh',self.rx[::-1],self.v)
    def test_identity(self):
        with self.assertRaises(ValueError):profile('over',[2,3],self.v)
    def test_missing(self):
        with self.assertRaises(ValueError):profile('fresh',self.rx,self.v[:1])
    def test_unphysical(self):
        for q in [-1,0,True]:
            with self.assertRaises(ValueError):profile('fresh',self.rx,[1,q])
