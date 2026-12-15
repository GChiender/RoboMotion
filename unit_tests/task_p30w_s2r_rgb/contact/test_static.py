import unittest
import numpy as np
from s2r_rgb import contact_static as c
class Check(unittest.TestCase):
    def test_angles(self):
        self.assertTrue(callable(getattr(c,'up',None)))
        self.assertTrue(np.allclose(c.up(np.array([0.,0.,0.,1.])),[0,0,1]))
        a=np.pi/4
        np.testing.assert_allclose(c.up(np.array([np.sin(a),0.,0.,np.cos(a)])),[0,1,0],atol=1e-10)
    def test_slope(self):
        self.assertTrue(callable(getattr(c,'plane',None)))
        starts=np.array([[1,-1,-.2],[-1,-1,.2],[1,1,-.2],[-1,1,.2]])
        n,s=c.plane(starts,np.tile([0,1.,0],(4,1)))
        np.testing.assert_allclose(n,np.array([.2,0,1])/np.hypot(.2,1),atol=1e-8)
        self.assertLess(s,1e-8)
    def test_motion(self):
        self.assertTrue(callable(getattr(c,'steady',None)))
        m=np.zeros((40,3));m[:,2]=9.81
        xs=[np.zeros((100,16)),np.zeros((40,3)),np.zeros((5,3)),m]
        self.assertTrue(c.steady(*xs))
        for i in range(3):
            xs[i][0,0]=.06
            self.assertFalse(c.steady(*xs))
            xs[i][0,0]=0.
    def test_rotation(self):
        self.assertTrue(callable(getattr(c,'fit_rot',None)))
        p=np.array([.1,.2,.94])
        x=p/np.linalg.norm(p);q=np.array([-.03,.18,.96]);y=q/np.linalg.norm(q)
        R,_,_=c.fit_rot(x,y)
        np.testing.assert_allclose(R@x,y,atol=1e-9)
        np.testing.assert_allclose(R@R.T,np.eye(3),atol=1e-9)
        self.assertAlmostEqual(np.linalg.det(R),1.)
    def test_segments(self):
        self.assertTrue(callable(getattr(c,'latest',None)))
        self.assertEqual(c.latest([1]*6+[0]+[1]*5+[0,1]),slice(7,12))
        with self.assertRaises(ValueError):c.latest([1]*3+[0,1])
