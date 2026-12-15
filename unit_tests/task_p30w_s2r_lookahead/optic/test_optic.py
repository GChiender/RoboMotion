import unittest
import numpy as np
from s2r_lookahead.optic_gpu import alter


class TestImages(unittest.TestCase):
    def test_areas(self):
        a=np.full((8,12,3),210,np.uint8)
        for mode,n in [('cover25',3),('cover50',6)]:
            b=alter(a,mode,a)
            self.assertEqual(np.count_nonzero(a!=b),8*n*3)
        self.assertEqual(alter(a,'dark',a).max(),21)
        self.assertEqual(alter(a,'black',a).max(),0)
        self.assertTrue((a==210).all())

    def test_freeze(self):
        a=np.full((8,12,3),210,np.uint8)
        b=np.zeros_like(a)
        self.assertTrue(np.array_equal(alter(a,'old20',b),b))
        with self.assertRaises(ValueError):alter(a,'invalid',b)

from s2r_lookahead.optic_stop import trailing,span
M=1_000_000


class TestWait(unittest.TestCase):
    def test_clock_and_future(self):
        clock=np.arange(5)*5*M
        value=np.array([4,3,2,1,9])
        self.assertEqual(trailing(clock,clock,value,5*M,15*M,15*M,5*M),(3,True))
        self.assertEqual(trailing(clock,clock,value,5*M,20*M,15*M,5*M),(3,True))
        self.assertFalse(trailing(clock,clock,value,5*M,21*M,15*M,5*M)[1])
        self.assertFalse(trailing(clock,clock,value,-1,20*M,20*M,5*M)[1])

    def test_clock_gap(self):
        clock=np.array([0,4,10,14])*M
        self.assertFalse(trailing(clock,clock,np.zeros(4),0,14*M,14*M,5*M)[1])

    def test_consecutive(self):
        rows=[dict(seq=i,board_ns=t*M,clean=s) for i,t,s in
              [(0,0,1),(1,100,1),(2,200,1),(3,300,0),(4,400,1),(5,900,1)]]
        self.assertEqual(span(rows,'clean'),200)
        self.assertEqual(span(rows[:1],'clean'),0)

from s2r_lookahead.optic_score import count

class TestTruth(unittest.TestCase):
    def test_unknown_is_not_clear(self):
        rows=[dict(group='restart',obstacle=0,scene=1,alarm=1,obstructed=0,batch=1)]
        z=count(rows)
        self.assertEqual((z['negative_scene'],z['fp_scene'],z['clear'],z['clear_alarm']),(1,1,0,0))

    def test_missed_person_despite_scene(self):
        rows=[dict(group='main',obstacle=0,scene=1,alarm=1,obstructed=0,occupied=1,person_risk=0,
                   matches=0,extra=1,people_gt=1,clear=0,batch=2)]
        z=count(rows)
        self.assertEqual((z['miss'],z['miss_person_risk'],z['miss_box'],z['extra_box']),(0,1,1,1))

    def test_ambiguous_person(self):
        rows=[dict(group='main',obstacle=1,scene=1,alarm=0,obstructed=0,occupied=None,
                   matches=0,extra=0,people_gt=1,clear=0,batch=1)]
        z=count(rows)
        self.assertEqual((z['risk'],z['occupied'],z['miss'],z['miss_person_risk']),(1,0,1,0))
