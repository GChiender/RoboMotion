import unittest
import numpy as np
import integral as i
class Checks(unittest.TestCase):
    def test_drift(self):
        t=np.array([1766666666666666666,1766666666666666670])
        np.testing.assert_allclose(i.at(t,np.array([[3.],[7.]]),t[:1]+1),[[4.]])
        with self.assertRaises(ValueError):i.at(t,np.array([[3.],[7.]]),t[1:]+1)
    def test_gap(self):
        t=np.array([0,1,25])*1000000
        self.assertEqual(i.gaps(t,t,10).tolist(),[1])
    def test_gyro(self):
        q=np.eye(4)[[3,2]]
        np.testing.assert_allclose(i.orientation(q)[1][:,-1],[0,180])
