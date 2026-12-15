import unittest
import numpy as np
from s2r_hipphase.score import slots,split,project,diagnose,instability
class TestScore(unittest.TestCase):
    def test_window(self):
        mt=np.arange(6,dtype='i8')*2000000
        self.assertEqual(slots(mt,np.array([100000,3999999])).tolist(),[0,2])
    def test_age(self):
        with self.assertRaises(ValueError):slots(np.array([0,2000000]),np.array([1000000]))
    def test_ambiguity(self):
        with self.assertRaises(ValueError):slots(np.array([0,500000]),np.array([200000]))
    def test_gap(self):
        with self.assertRaises(ValueError):slots(np.array([0,3000000]),np.array([-1200000]))
    def test_period(self):
        self.assertEqual(split(0,3000000000,3120000000)['stop'],(3000000000,3270000000))
    def test_early(self):
        with self.assertRaises(ValueError):split(0,8000000,8000001)
    def test_projection(self):
        self.assertEqual(project(np.array([[2,0,0,2]]))[0],1)
    def test_flag(self):
        x=np.zeros((2,42));x[:,2]=.52;x[:,3]=1
        self.assertFalse(instability(x)[0])
        x[0,2]=.34
        self.assertTrue(instability(x)[0])
    def test_tip(self):
        x=np.zeros((2,42));x[:,2]=.55;x[:,4]=1
        self.assertTrue(instability(x)[0])
    def test_factor(self):
        r=diagnose([10.-(i&1)-2*(i>>3) for i in range(16)])
        np.testing.assert_allclose(r,[1,0,0,2])
    def test_synergy(self):
        np.testing.assert_allclose(diagnose([int(i<15) for i in range(16)]),[.25]*4)
