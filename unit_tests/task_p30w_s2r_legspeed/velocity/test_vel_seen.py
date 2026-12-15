import unittest
import numpy as np
from s2r_legspeed.vel_seen import selected,combined,trace,MS
class Seen(unittest.TestCase):
    def setUp(self):
        self.t=10*MS+np.arange(50)*2*MS
        self.events=np.array([25,45,65,85])*MS
        self.same=np.zeros((50,16),bool)
        self.same[16:19,np.arange(16)%4!=3]=True
    def test_equal(self):
        self.assertEqual(selected(self.t,self.events,1000)[0],6)
    def test_right(self):
        self.assertEqual(selected(self.t,self.events,999)[0],7)
    def test_wrong(self):
        with self.assertRaises(ValueError):selected(self.t,self.events,-1)
    def test_denied(self):
        with self.assertRaises(ValueError):selected(self.t,self.events-20*MS,500)
    def test_seen(self):
        row=trace(self.t,self.events,self.same,0)
        self.assertEqual(row['between'],2)
        self.assertEqual(row['second_repeat'],1)
        self.assertEqual(row['max_age_ms'],5.)
    def test_solo(self):
        self.same[16:19,1]=False
        row=trace(self.t,self.events,self.same,0)
        self.assertEqual(row['between'],0)
        self.assertEqual(row['any_axis'],2)
    def test_zero(self):
        self.same[:]=False
        self.assertEqual(trace(self.t,self.events,self.same,0)['max_age_ms'],1.)
    def test_mask(self):
        self.assertAlmostEqual(combined([dict(q='2'),dict(q='4')],'q'),10**.5)
    def test_no(self):
        self.assertIsNone(combined([],'q'))
