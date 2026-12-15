import unittest
import numpy as np
from s2r_wheelphase.phase_math import MS,transition,first,compare,relative
class Release(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(30)*MS*2
        self.m=np.zeros((30,16,6))
        self.m[:,12:,4]=5
        self.m[9:,12:,4]=3
    def run_case(self):return transition(self.t,self.m,10*MS,50*MS)
    def test_match(self): self.assertEqual(self.run_case(),9)
    def test_bad(self):
        self.m[15,12,4]=5
        with self.assertRaises(ValueError): self.run_case()
    def test_early(self):
        self.m[:9,12:,4]=3
        with self.assertRaises(ValueError): self.run_case()
    def test_twice(self):
        self.m[11,12:,4]=5
        with self.assertRaises(ValueError): self.run_case()
    def test_gap(self):
        self.t[11:]+=3*MS
        with self.assertRaises(ValueError): self.run_case()
    def test_invalid(self):
        self.m[11,2,0]=np.nan
        with self.assertRaises(ValueError): self.run_case()
class Persistent(unittest.TestCase):
    def setUp(self):self.t=np.arange(30)*MS*2
    def test_start(self):self.assertEqual(first(self.t,np.full(30,.5),.3,4*MS),0)
    def test_border(self):self.assertEqual(first(self.t,np.r_[np.zeros(9),np.ones(21)],.9,4*MS),18*MS)
    def test_brief(self):self.assertIsNone(first(self.t,np.r_[np.ones(20),np.zeros(10)],.9,4*MS))
    def test_signed(self):self.assertEqual(first(self.t,np.r_[np.ones(8),-np.ones(22)],.9,4*MS),16*MS)
    def test_tie(self):self.assertIsNone(first(self.t,np.ones(30),1,4*MS))
    def test_break(self):self.assertIsNone(first(self.t,np.r_[np.ones(15),0,np.ones(14)],.9,4*MS))
    def test_gap(self):
        self.t[6:]+=3*MS
        with self.assertRaises(ValueError):first(self.t,np.ones(30),.9,4*MS)
    def test_bad(self):
        with self.assertRaises(ValueError):first(self.t,np.ones(29),.9,4*MS)
class Bracket(unittest.TestCase):
    def sample(self,lower,upper,channel='dq',sign=1):
        return dict(status='estimated',interval_ms=[lower,upper],channel=channel,command_effort_change_nm_at_baseline=sign)
    def test_at_limit(self):self.assertEqual(compare(self.sample(2,4),self.sample(4,6)),(2,0,4,True))
    def test_over_limit(self):self.assertEqual(compare(self.sample(2,4),self.sample(5,7)),(3,1,5,False))
    def test_negative(self):self.assertEqual(compare(self.sample(6,8),self.sample(2,4)),(-4,-6,-2,False))
    def test_moving(self):self.assertIsNone(compare(dict(status='preexisting_motion'),self.sample(1,2)))
    def test_position(self):self.assertIsNone(compare(self.sample(2,4,'q'),self.sample(2,4,'q')))
    def test_opposite(self):self.assertIsNone(compare(self.sample(2,4),self.sample(4,6,sign=-1)))
    def test_range(self):
        with self.assertRaises(ValueError):compare(self.sample(6,4),self.sample(3,5))
class Relative(unittest.TestCase):
    def setUp(self):self.x=np.arange(6)*480
    def test_wheel(self):np.testing.assert_array_equal(relative(self.x,self.x+20),np.full(6,20))
    def test_tail(self):self.assertIsNone(relative(self.x,self.x[:-1]))
    def test_drop(self):self.assertIsNone(relative(self.x,np.delete(self.x,2)))
    def test_initial_shift(self):self.assertIsNone(relative(self.x,self.x+180))
    def test_backwards(self):self.assertIsNone(relative(self.x,self.x[::-1]))
    def test_folding(self):self.assertIsNone(relative(self.x,self.x+np.arange(6)*40))
