import unittest
import numpy as np
from s2r_obstruction.motion_delay import bracket,MS

class Bracket(unittest.TestCase):
    def setUp(self):
        self.old=np.tile([0.,1.],(16,1))
        self.new=np.tile([.002,3.],(16,1))

    def test_circular_prediction(self):
        self.old[-1,0]=np.pi-.001
        self.new[-1,0]=-np.pi+.001
        p,q,v,e0,e1,e2=bracket(1,1+2*MS,1+MS,self.old,self.new)
        np.testing.assert_allclose(p[:-1],.001)
        np.testing.assert_allclose(q[:-1],.001)
        self.assertAlmostEqual(q[-1],np.pi)
        np.testing.assert_allclose(v,2.)
        np.testing.assert_allclose(e0,-.002)
        np.testing.assert_allclose(e1,0.,atol=1e-12)
        np.testing.assert_allclose(e2,0.,atol=1e-12)

    def test_exact_time_and_stationary(self):
        x=self.old.copy()
        p,q,v,e0,e1,e2=bracket(1,1+4*MS,1,x,x)
        np.testing.assert_allclose(p,0.)
        np.testing.assert_allclose(q,0.)
        np.testing.assert_allclose(v,1.)
        np.testing.assert_allclose(e0,0.)
        np.testing.assert_allclose(e1,.004)
        np.testing.assert_allclose(e2,0.)

    def test_refusal(self):
        for times in [(1,2,2),(2,1,1),(1,4*MS+2,1),(0,1,0)]:
            with self.assertRaises(ValueError):bracket(*times,self.old,self.new)
        self.old[0,1] = np.nan
        with self.assertRaises(ValueError):bracket(2,4,3,self.old,self.new)
