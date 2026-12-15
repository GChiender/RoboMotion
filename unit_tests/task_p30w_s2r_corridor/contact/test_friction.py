import numpy as np
import unittest
from s2r_corridor import contact_score as c

class TestSlip(unittest.TestCase):
    def test_bound(self):
        p=np.zeros((2,4,3))
        p[0,1,1]=1.
        use=np.array([[True,True,False,False],[True,False,False,False]])
        b=c.minimum(p,np.full((2,4),.1),use)
        self.assertAlmostEqual(b[0],.4)
        self.assertTrue(np.isnan(b[1]))
        np.testing.assert_allclose(c.minimum(p+[15,3,2],np.full((2,4),.1),use),b)
    def test_tangent(self):
        aux=np.array([[50.,-100.,200.],[0.,0.,0.]])
        np.testing.assert_array_equal(c.velocity(aux),[[-2.,4.],[0.,0.]])
