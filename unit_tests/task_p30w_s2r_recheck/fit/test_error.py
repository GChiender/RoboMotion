from s2r_recheck import errors as e
import numpy as np
import unittest
class Analysis(unittest.TestCase):
    def test_unwrap(self):
        self.assertTrue(callable(getattr(e,'yaw',None)))
        a=np.deg2rad([178,179,181,183])/2
        q=np.array([np.zeros(4),np.zeros(4),np.sin(a),np.cos(a)]).T
        np.testing.assert_allclose(e.yaw(q),[0,1,3,5],atol=1e-6)
        with self.assertRaises(ValueError):e.yaw(q*0)
    def test_peak(self):
        self.assertTrue(callable(getattr(e,'signal',None)))
        t=np.arange(1200)*5000000
        x=np.sin(2*np.pi*t/1e8)
        self.assertAlmostEqual(e.signal(t,x)['peak_hz'],10.,places=3)
        with self.assertRaises(ValueError):e.signal(t[::-1],x)
    def test_score_zero(self):
        self.assertTrue(callable(getattr(e,'window',None)))
        np.testing.assert_array_equal(e.window(np.array([1,2,3,4,5]),3,4),[False,False,True,True,False])
