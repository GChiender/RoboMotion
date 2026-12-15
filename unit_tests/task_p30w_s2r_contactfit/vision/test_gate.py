import unittest
import numpy as np
from s2r_contactfit.vision_gate import evidence


class Prefix(unittest.TestCase):
    def setUp(self):
        self.time=np.arange(0,515,5,dtype=np.int64)*1000000
        self.rx=self.time+1000000
        self.rate=np.zeros(len(self.rx))
    def test_insufficient(self):
        self.assertEqual(evidence(self.time,self.rx,self.rate,self.rx[99]),'short')
    def test_later_is_invisible(self):
        self.rate[101]=.4
        self.assertEqual(evidence(self.time,self.rx,self.rate,self.rx[100]),'quiet')
        self.assertEqual(evidence(self.time,self.rx,self.rate,self.rx[101]),'moving')
    def test_high(self):
        self.rate[1]=.05001
        self.assertEqual(evidence(self.time,self.rx,self.rate,self.rx[100]),'moving')
    def test_age(self):
        self.assertEqual(evidence(self.time,self.rx,self.rate,self.rx[-1]+20000001),'stale')
    def test_missing(self):
        self.assertEqual(evidence(self.time[::3],self.rx[::3],self.rate[::3],self.rx[-1]),'gap')
    def test_invalid(self):
        self.rate[100]=np.nan
        self.assertEqual(evidence(self.time,self.rx,self.rate,self.rx[-1]),'invalid')
