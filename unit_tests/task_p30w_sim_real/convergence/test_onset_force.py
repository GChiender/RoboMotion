import unittest
import numpy as np
import onset_force as f

class Force(unittest.TestCase):
    def test_f1_coupling(self):
        m=np.array([[2.,1.],[1.,3.]])
        b=np.array([2.,1.])
        p=f.project(m,b,.5,[0])
        np.testing.assert_allclose(p,[[1.75/9.5,-.5/9.5]])
        np.testing.assert_allclose(p@np.array([0,2.]),[-1./9.5])
        self.assertRaises(ValueError,f.project,m,b,0.,[0])

    def test_f2_increment(self):
        t=np.array([0,10,20])
        u=np.array([0,7,10,20])
        a=np.array([[1.,2.],[0.,-4.]])
        b=np.array([[.5,.5],[1.,1.],[0.,-3.]])
        x,y=f.paired(t,a,u,b)
        np.testing.assert_array_equal(x,t)
        np.testing.assert_allclose(y,[[.5,-.5],[0.,1.]])
        self.assertRaises(ValueError,f.paired,t,a,u[:-1],b[:-1])

    def test_f3_strict(self):
        t=np.array([5,15,25,35])
        a=np.array([0.,.01,-.010001,.010002])
        self.assertEqual(f.crossing(t,a,.01),25)
        self.assertIsNone(f.crossing(t,a,.02))
        self.assertRaises(ValueError,f.crossing,t[::-1],a,.01)

    def test_f4_early(self):
        c=f.tc.load_case(f.tc.CASES[2])
        x=f.replay(c,'midCommon',25*f.MS)
        self.assertGreater(len(x['t']),40)
        self.assertEqual(x['t'][0],0)
        np.testing.assert_allclose(np.diff(x['dq'][:,f.INTS],axis=0),x['dv'].sum(2),atol=1.e-10)
        x['dv'][0,0,0]+=.1
        self.assertRaises(AssertionError,f.check,x)

    def test_f5_separate_units(self):
        # Use the observed absolute solver residual as a reporting fixture.
        x=dict(t=np.array([0,500000]),dq=np.zeros((2,16)),dv=np.zeros((1,2,1)),
               error=np.array([[1.e-13,1.32e-8,2.e-16,0.]]))
        self.assertFalse(f.reject(x))
        for col in (0,1,2,3):
            y=dict(x,error=x['error'].copy())
            y['error'][0,col]=1.e-5
            self.assertTrue(f.reject(y))
