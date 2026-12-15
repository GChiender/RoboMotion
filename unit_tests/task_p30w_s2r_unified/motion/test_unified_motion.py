import unittest
from s2r_unified.motion import FIT, LEVELS, SCORES, rank

class MotionTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(clip=c, mm=k, on_ms=0., **{f:1. for f in SCORES}) for c in FIT for k in LEVELS]

    def test_M1_preserve_onset(self):
        for r in self.rows:
            if r['mm']==2:
                r['on_ms']=5.
                r['start_deg']=.1
            if r['mm']==-2:
                r['start_deg']=.5
        best=rank(self.rows)[0]
        self.assertEqual(best.get('mm',best.get('pct')),-2)

    def test_M1_seven_scores(self):
        for r in self.rows:
            if r['mm']==4:
                r['brake_abs']=.3
        self.assertAlmostEqual(rank(self.rows)[0]['score'],.9)
        self.assertEqual(rank(self.rows)[0]['mm'],4)

    def test_M1_incomplete(self):
        for data in (self.rows[1:],self.rows+[self.rows[-1]],self.rows[:-1]+[dict(self.rows[-1],clip='D7')]):
            with self.assertRaises(ValueError):
                rank(data)

    def test_M1_denominator(self):
        for bad in (None,0.,-1.,float('nan')):
            self.rows[0]['stop_deg']=bad
            with self.assertRaises(ValueError):
                rank(self.rows)

    def test_M1_one_side(self):
        self.rows[1]['on_ms']=-5.
        self.rows[1]['start_w']=0.
        self.assertEqual(rank(self.rows)[0]['mm'],0)
        self.assertFalse(rank(self.rows)[-1]['eligible'])

import numpy as np
from s2r_unified.motion import brake

class BrakeTests(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-2,8,2,dtype=np.int64)*1_000_000
        self.m=np.zeros((5,4,6))
        self.m[:,:,4]=3.
        self.m[2:,:,4]=5.

    def test_M2_transition(self):
        self.assertEqual(brake(self.t,self.m,0),2_000_000)

    def test_M2_all_four(self):
        self.m[2,1,4]=3.
        with self.assertRaises(ValueError):
            brake(self.t,self.m,0)

    def test_M2_duplicate(self):
        self.m[3,:,4]=3.
        with self.assertRaises(ValueError):
            brake(self.t,self.m,0)

    def test_M2_gap(self):
        self.t[2:]+=3_000_000
        with self.assertRaises(ValueError):
            brake(self.t,self.m,0)

from s2r_unified.motion import arc

class ArcTests(unittest.TestCase):
    def setUp(self):
        a=np.radians([170.,179.,-179.,-170.])/2
        self.q=np.array([np.zeros(4),np.zeros(4),np.sin(a),np.cos(a)]).T
        self.t=10**18+2_000_000*np.arange(4,dtype=np.int64)

    def test_M4_wrap(self):
        result=arc(self.t,self.q,self.t)
        self.assertAlmostEqual(result.sum(),20.)
        np.testing.assert_allclose(result,[9,2,9])

    def test_M4_interpolation(self):
        inner=np.array([self.t[0],self.t[0]+3_000_000,self.t[-1]])
        np.testing.assert_allclose(arc(self.t,self.q,inner),[10.,10.])

    def test_M4_missing(self):
        with self.assertRaises(ValueError):
            arc(self.t,self.q,self.t-100)

    def test_M4_order(self):
        with self.assertRaises(ValueError):
            arc(self.t,self.q,self.t[::-1])
