from unittest import TestCase
import numpy as np
from s2r_linkbudget.speed_score import coverage,MS

class Clock(TestCase):
    def setUp(self):
        self.rows=np.array([[7,0,8*MS,90*MS,160*MS,0],[8,100*MS,108*MS,190*MS,260*MS,0]],dtype='i8')
        self.old=np.array([60*MS,60*MS])
    def check(self,duration):
        a=[]
        r,cap=coverage('test',self.rows,np.array([30*MS,duration]),self.old,a)
        self.assertEqual(len(a),101)
        self.assertEqual(a[-1]['strict_ok'],r[0]['guaranteed'])
        self.assertEqual(a[-1]['tick_ok'],r[0]['native_tick_ok'])
        return r[0],cap
    def test_allowance(self):
        a,b=self.check(30*MS)
        self.assertEqual((a['guaranteed'],b),(1,100))
        c,d=self.check(30*MS+1)
        self.assertEqual(c['guaranteed'],0)
        self.assertAlmostEqual(d,99.999999)
    def test_only_self(self):
        r,_=self.check(50*MS+1)
        self.assertEqual((r['self_ok'],r['continuous']),(2,0))
    def test_before_dequeue(self):
        self.old[1]=71*MS
        with self.assertRaises(ValueError):self.check(40*MS)
    def test_missing(self):
        self.rows[1,0]=9
        with self.assertRaises(ValueError):self.check(40*MS)
