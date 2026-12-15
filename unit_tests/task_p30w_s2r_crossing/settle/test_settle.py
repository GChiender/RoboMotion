import unittest
from s2r_crossing.settle import selected,SITES,KINDS


class Scope(unittest.TestCase):
    def setUp(self):
        self.jobs=[['standard','medium',s,k,'lookout'] for s in SITES for k in KINDS]
    def test_S1_matrix(self):
        self.assertEqual(selected(self.jobs+[['4451','medium',*self.jobs[0][2:]]]),self.jobs)
    def test_S1_incomplete(self):
        for m in (self.jobs[:-1],self.jobs+[self.jobs[0]],self.jobs[:-1]+[self.jobs[0]]):
            with self.assertRaises(ValueError):selected(m)

import numpy as np
from s2r_crossing.settle_score import compare


class HandOff(unittest.TestCase):
    def setUp(self):
        self.raw=np.zeros((16,12))
        self.raw[1:]=1
        self.cmd=np.zeros((16,3))
        self.cmd[0,0]=.01
        self.cap=np.arange(16)>0
        self.leg=self.raw.copy()
        self.leg[1:12]=np.arange(1,12)[:,None]/12

    def test_S2_known(self):
        self.assertEqual(compare(self.leg,self.raw,self.cmd,self.cap),11)
        self.assertEqual(compare(self.raw,self.raw,self.cmd,~self.cap),0)

    def test_S2_no_motion(self):
        self.cmd[2,1]=.01
        with self.assertRaises(ValueError):compare(self.leg,self.raw,self.cmd,self.cap)

    def test_S2_shift(self):
        with self.assertRaises(ValueError):compare(np.roll(self.leg,1,axis=0),self.raw,self.cmd,self.cap)

    def test_S2_gap(self):
        with self.assertRaises(ValueError):compare(self.leg,self.raw[1:],self.cmd,self.cap)
