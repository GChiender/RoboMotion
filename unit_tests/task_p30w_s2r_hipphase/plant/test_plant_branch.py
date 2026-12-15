import unittest as ut
import numpy as np
from s2r_hipphase.plant_math import arm_tape,directional,MS,STEP
class Tape(ut.TestCase):
    def setUp(self):
        self.tx=np.arange(-10,25,2)*MS
        self.st=np.array([-9,1,11,21])*MS
        self.clock=np.arange(0,16*MS,STEP)
        self.u=np.tile((self.tx/MS)[:,None,None],(1,16,6))
        self.s=np.tile((self.st/MS+100)[:,None,None],(1,16,6))
    def tape(self,k):
        return arm_tape(k,0,self.clock,self.tx,self.u,self.st,self.s)
    def test_main_delay(self):self.assertEqual(self.tape('record')[0,0,0],-4)
    def test_main_now(self):self.assertEqual(self.tape('record')[0,4,0],0)
    def test_old(self):self.assertEqual(self.tape('hips')[8,0,0],0)
    def test_switch(self):self.assertEqual(self.tape('hips')[10,0,0],101)
    def test_keep_nonhip(self):self.assertEqual(self.tape('hips')[10,6,0],4)
    def test_substitute(self):self.assertEqual(self.tape('free')[10,6,0],101)
    def test_wheel_lag(self):self.assertEqual(self.tape('wheel55')[11,13,0],0)
    def test_hip_now(self):self.assertEqual(self.tape('hip0')[0,0,0],0)
    def test_hip8(self):self.assertEqual(self.tape('hip8')[0,0,0],-8)
    def test_invalid(self):
        with self.assertRaises(ValueError):self.tape('custom')
    def test_bad_samples(self):
        self.tx[2]=self.tx[1]
        with self.assertRaises(ValueError):self.tape('record')
    def test_not_known(self):
        self.s[1,1,1]=np.nan
        with self.assertRaises(ValueError):self.tape('hips')
class Consistency(ut.TestCase):
    def setUp(self):
        self.signs=[1,1,-1,-1]
    def test_uniform(self):self.assertEqual(directional([[.011]*5]*4,self.signs),(True,False))
    def test_reverse(self):self.assertEqual(directional([[-.011*s]*4 for s in self.signs],self.signs),(False,True))
    def test_threshold(self):self.assertEqual(directional([[.01]*2]*4,self.signs),(True,False))
    def test_small(self):self.assertEqual(directional([[.009]*2]*4,self.signs),(False,False))
    def test_fraction(self):self.assertEqual(directional([[.04,.05,.05,-.02,-.01]]*4,self.signs),(False,False))
    def test_missing(self):
        with self.assertRaises(ValueError):directional([[.01]]*3,self.signs)
    def test_sides(self):
        with self.assertRaises(ValueError):directional([[.01]]*4,[1]*4)
