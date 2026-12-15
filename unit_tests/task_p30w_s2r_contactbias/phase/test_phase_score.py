import unittest
import numpy as np
from s2r_contactbias.phase_math import MS,energy,segment,weighted,paired

class TestEnergy(unittest.TestCase):
    def test_common(self):self.assertEqual(energy(np.ones((6,4))).get('common'),1.)
    def test_diag(self):self.assertEqual(energy(np.array([[2.,-2.,-2.,2.]])).get('diagonal'),2.)
    def test_left(self):self.assertEqual(energy(np.array([[2.,-2.,2.,-2.]])).get('left'),2.)
    def test_front(self):self.assertEqual(energy(np.array([[2.,2.,-2.,-2.]])).get('front'),2.)
    def test_total(self):self.assertEqual(energy(np.array([[2.,0.,0.,0.]])).get('hip'),1.)
    def test_bad(self):
        with self.assertRaises(ValueError):energy(np.ones((2,5)))
    def test_empty(self):
        with self.assertRaises(ValueError):energy(np.ones((0,4)))
    def test_nan(self):
        with self.assertRaises(ValueError):energy(np.array([[1.,2.,3.,np.nan]]))

class TestWindows(unittest.TestCase):
    def setUp(self):self.t=np.arange(481)*MS
    def test_left(self):np.testing.assert_array_equal(segment(self.t,0,0,40),np.arange(1,40))
    def test_next(self):np.testing.assert_array_equal(segment(self.t,0,40,80),np.arange(40,80))
    def test_whole(self):np.testing.assert_array_equal(segment(self.t,0,0,480),np.arange(1,480))
    def test_bad(self):
        with self.assertRaises(ValueError):segment(self.t,0,40,40)
    def test_end(self):
        with self.assertRaises(ValueError):segment(self.t,0,0,481)
    def test_empty(self):
        with self.assertRaises(ValueError):segment(self.t[::100],0,0,40)

class TestAggregation(unittest.TestCase):
    def test_equal(self):self.assertEqual(weighted({'a':[2,2,2],'b':[2]}),2.)
    def test_balance(self):self.assertEqual(weighted({'a':[0,0],'b':[2]}),2**.5)
    def test_empty(self):
        with self.assertRaises(ValueError):weighted({})
    def test_nonfinite(self):
        with self.assertRaises(ValueError):weighted({'q':[1,np.nan]})
    def test_compare(self):self.assertEqual(paired({'a':[2],'b':[8]},{'a':[1],'c':[1]}),(1,2.,1.,1))
    def test_no_pair(self):self.assertEqual(paired({'a':[1]},{'b':[1]}),(0,None,None,None))
