import unittest
import numpy as np
from s2r_support import short

class Horizon(unittest.TestCase):
    def test_h1_strictly_earlier(self):
        t=np.array([1797070548480003265,1797070548482003265],np.int64)
        self.assertEqual(short.seed(t,t[1],2000000),0)
    def test_h1_wrong_clock(self):
        for a in ([1.,2.],[1,1],[3,2]):
            with self.assertRaises(ValueError):short.seed(np.array(a),3,2)
        with self.assertRaises(ValueError):short.seed(np.asarray([1,2]),2.,2)
    def test_h1_missing(self):
        with self.assertRaises(ValueError):short.seed(np.asarray([1,2]),1,2)
        with self.assertRaises(ValueError):short.seed(np.asarray([1,2]),9,2)
    def test_h1_gap(self):
        with self.assertRaises(ValueError):short.coverage(np.asarray([2,4,7,8]),4,10,2)
        with self.assertRaises(ValueError):short.coverage(np.asarray([2,4,6]),4,10,2)
        self.assertEqual(short.coverage(np.asarray([2,4,6,8]),4,8,2),slice(1,3))
    def test_h2_mit_counter(self):
        a=np.zeros((3,16,7));a[:,:,6]=np.array([199,0,1])[:,None]
        self.assertTrue(short.counter(a))
        a[1,0,6]=1
        self.assertFalse(short.counter(a))
    def test_h2_mit_missing(self):
        a=np.zeros((3,16,7));a[:,:,6]=np.array([199,0,2])[:,None]
        self.assertFalse(short.counter(a))
    def test_h3_confirmation(self):
        self.assertEqual(short.confirm([1.,2.,2.,1.,2.,2.,2.],1),6)
        self.assertEqual(short.confirm([2.,2.,2.],1),2)
        self.assertIsNone(short.confirm([1.,1.,2.,2.],1))
    def test_h4_groups(self):
        x=np.ones((3,16));x[:,12:]=8
        z=short.axis_rmse(x)
        np.testing.assert_array_equal(z,np.r_[np.ones(12),np.ones(4)*8])
        with self.assertRaises(ValueError):short.axis_rmse(x[:,:12])
    def test_h5_velocity(self):
        x=np.arange(12).reshape(4,3);g=np.array([.04,.003,.006,0])
        np.testing.assert_allclose(short.inverse(x,g,'near'),[-6,-7,-8])
        np.testing.assert_allclose(short.inverse(x,g,'rolling'),[-4.5,-5.5,0])
        np.testing.assert_allclose(short.inverse(x,g,'zero'),[0,0,0])
    def test_h5_velocity_reject(self):
        with self.assertRaises(ValueError):short.inverse(np.zeros((4,3)),np.ones(4),'near')
    def test_h7_quat(self):
        rot=np.sqrt(.5)
        a=np.array([0.,0.,rot,rot])
        np.testing.assert_allclose(short.multiply(a,a),[0,0,1,0],atol=1e-12)
        b=np.array([rot,0.,0.,rot])
        np.testing.assert_allclose(short.multiply(a,b),[.5,.5,.5,.5],atol=1e-12)
        np.testing.assert_allclose(short.multiply(short.multiply(a,b),b*[-1,-1,-1,1]),a,atol=1e-12)
    def test_h7_bad_quat(self):
        with self.assertRaises(ValueError):short.multiply(np.zeros(4),np.array([0,0,0,1]))
