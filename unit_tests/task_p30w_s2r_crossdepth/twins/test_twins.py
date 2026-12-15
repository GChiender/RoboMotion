import unittest
import numpy as np
from s2r_crossdepth.twins import MS,intersect,runs,gyro,delayed,persistent,event

class Windows(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(intersect([(0,10),(30,51)],[(2,5),(8,30),(50,60)]),[(2,5),(8,10),(50,51)])
    def test_overlap_invalid(self):
        with self.assertRaises(ValueError):intersect([(2,10),(7,19)],[(1,15)])
    def test_half_open(self):
        self.assertEqual([event(t,[('L',10,40),('R',40,60)]) for t in (10,39,40,60)],['L','L','R','outside'])
    def test_age(self):
        self.assertEqual(delayed([1,101,202,402],100),[(201,202),(302,402)])
    def test_age_bad_clock(self):
        with self.assertRaises(ValueError):delayed([1,1],20)
    def test_join_adjacent(self):
        self.assertEqual(runs([0,10,20,90,100],[True,True,True,False,True],20),[(0,40)])
    def test_missing_not_frozen(self):
        self.assertEqual(persistent([3,4,6,7,8],[0,100*MS,200*MS,300*MS,400*MS],[True]*4),
                         [False,False,False,False,True])
    def test_long_gap(self):
        self.assertEqual(persistent([1,2,3,4],[0,170*MS,270*MS,370*MS],[True]*3),[False,False,False,True])
    def test_bad_transition_count(self):
        with self.assertRaises(ValueError):persistent([1,2],[0,100],[])
    def test_invalid_imu(self):
        self.assertIsNone(gyro(np.array([0,10,15])*MS,np.zeros((3,3)),9*MS,12*MS))
    def test_exact_edge(self):
        result=gyro(np.array([0,10,15])*MS,np.ones((3,3)),10*MS,15*MS)
        self.assertEqual(result,(1.,1.7320508075688772))
    def test_ramp(self):
        t=np.arange(0,31,5)*MS+1797070548479712766
        rates=np.zeros((7,3));rates[:,2]=np.arange(7)
        result=gyro(t,rates,int(t[0])+2*MS,int(t[0])+12*MS)
        self.assertIsInstance(result,tuple)
        self.assertAlmostEqual(result[0],1.4)
    def test_bad_imu_finite(self):
        with self.assertRaises(ValueError):gyro(np.array([0,1]),np.full((2,3),np.nan),0,1)

class Pair(unittest.TestCase):
    def test_unequal(self):
        from s2r_crossdepth.twins import nearest
        self.assertEqual(nearest([4,17,40],[1,5,12,57]),[1,2,3])
    def test_backward(self):
        from s2r_crossdepth.twins import nearest
        with self.assertRaises(ValueError): nearest([1,2],[3,2])
    def test_tie(self):
        from s2r_crossdepth.twins import nearest
        self.assertEqual(nearest([2],[1,3]),[0])
