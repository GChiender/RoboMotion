import unittest
import numpy as np
from s2r_contactbias.phase_math import MS,held,offsets,phase,phenotype
class TestBoard(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(20,dtype='i8')*2*MS
        self.j=np.arange(20)+2
    def take(self,q):return held(self.t,self.j,np.array(q,dtype='i8'),4*MS)
    def test_prior(self):self.assertEqual(self.take([3*MS])[0],3)
    def test_tie(self):self.assertEqual(self.take([4*MS])[0],4)
    def test_prior_boundary(self):
        with self.assertRaises(ValueError):self.take([-1])
    def test_after(self):
        with self.assertRaises(ValueError):self.take([44*MS])
    def test_gap(self):
        self.t[5:]+=3*MS
        with self.assertRaises(ValueError):self.take([0,16*MS])
    def test_nonmonotone(self):
        self.t[5]=self.t[4]
        with self.assertRaises(ValueError):self.take([3*MS,14*MS])
    def test_short(self):
        self.j=self.j[:-1]
        with self.assertRaises(ValueError):self.take([10*MS])
    def test_future(self):
        got=self.take([4*MS,7*MS]);self.j[4:]=15
        np.testing.assert_array_equal(got,self.take([4*MS,7*MS]))
    def test_offsets(self):self.assertEqual(offsets(np.arange(400)*5*MS,130*MS,1300*MS,0),[26,146])
    def test_strict_end(self):self.assertEqual(offsets(np.arange(400)*5*MS,130*MS,1210*MS,0),[26])
    def test_stagger(self):self.assertEqual(offsets(np.arange(400)*5*MS,131*MS,1300*MS,300),[87])
    def test_prefix(self):
        with self.assertRaises(ValueError):offsets(np.arange(400)*5*MS,40*MS,1400*MS,0)
    def test_range(self):
        with self.assertRaises(ValueError):offsets(np.arange(400)*5*MS,40*MS,1400*MS,600)
class TestPhase(unittest.TestCase):
    def test_switch(self):self.assertEqual(phase(np.r_[np.full(6,-7.),np.zeros(16),[5]*3],5.),'switch')
    def test_ambiguous(self):self.assertEqual(phase(np.r_[np.full(23,-7.),[8]*2],5.),'unclear')
    def test_border(self):self.assertEqual(phase(np.full(25,-5.),5.),'sustained')
    def test_shape(self):
        with self.assertRaises(ValueError):phase(np.zeros(24),.2)
    def test_quiet(self):self.assertEqual(phase(np.zeros(25),.5),'unclear')
    def test_finite(self):
        with self.assertRaises(ValueError):phase(np.r_[np.ones(24),np.nan],.5)
    def test_side(self):self.assertEqual(phase(np.full(25,5.),5.),'sustained')
    def test_limit(self):
        with self.assertRaises(ValueError):phase(np.ones(25),0)
class TestFlags(unittest.TestCase):
    def setUp(self):
        self.z=np.ones((25,4))*9
        self.z[:,[0,3]]=1
        self.m=np.zeros((25,16,6))
        self.m[:,12:,4]=3
    def test_level(self):self.assertEqual(phenotype(self.z,self.m).get('diag_mm'),8.)
    def test_sign(self):self.assertEqual(phenotype(self.z[:,::-1],self.m).get('diag_mm'),8.)
    def test_motion(self):self.assertEqual(phenotype(self.z,self.m).get('group'),'sustained')
    def test_hold(self):
        self.m[:,12:,4]=5
        self.assertEqual(phenotype(self.z,self.m).get('group'),'hold')
    def test_start(self):
        self.m[0,12:,4]=5
        self.assertEqual(phenotype(self.z,self.m).get('group'),'entry')
    def test_conflict(self):
        self.m[2,12,4]=5
        with self.assertRaises(ValueError):phenotype(self.z,self.m)
    def test_wheel(self):
        self.m[:,12,1]=5
        self.m[20:,12,1]=-4
        self.assertEqual(phenotype(self.z,self.m).get('target'),'switch')
    def test_weak(self):self.assertEqual(phenotype(self.z,self.m,10).get('group'),'unclear')
    def test_diagonal(self):
        self.z[-5:]=self.z[-5:, [1,0,3,2]]
        self.assertEqual(phenotype(self.z,self.m).get('group'),'switch')
