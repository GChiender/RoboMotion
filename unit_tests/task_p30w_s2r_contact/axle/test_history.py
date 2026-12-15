from s2r_contact import history as h
import numpy as np
import unittest


class Boundary(unittest.TestCase):
    def test_active(self):
        t=np.arange(6)
        a=np.zeros((6,16,7));a[:,:,4]=np.array([5,5,3,3,3,5])[:,None]
        self.assertEqual(h.walk(t,a),(2,5))
        a[3,7,4]=5
        with self.assertRaises(ValueError):h.walk(t,a)
    def test_order(self):
        t=np.arange(0,201,2)*1000000
        i=h.epochs(t,0,200000000,10)
        self.assertEqual(i.tolist(),list(range(0,100,10)))
        with self.assertRaises(ValueError):h.epochs(t[::3],0,200000000,10)
    def test_split(self):
        gap=np.array([[.0001,.03,.01,.02]])
        load=np.array([[120.,10.,150.,80.]])
        np.testing.assert_array_equal(h.classify(gap,load,load),[[1,-1,0,-1]])
        load[0,1]=100.
        self.assertEqual(h.classify(gap,load,load)[0,1],0)
