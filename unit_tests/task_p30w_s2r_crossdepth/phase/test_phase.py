import unittest
import numpy as np
from s2r_newaisle.grip import FIT,ARMS
from s2r_crossdepth.phase import holding,shape,select,center,travel

class PhaseTest(unittest.TestCase):
    def setUp(self):
        self.u=np.array([[0.,0.,0.,0.,5.,60.]]*4)
        self.rows=[dict(clip=c,arm=a,hold=1.,wheel_rmse=1.,leg_rmse=1.,gyro_rmse=1.,tilt_rmse_deg=1.)
                for c in FIT for a in (0.,.01,*ARMS)]
    def test_P1_immediate(self):
        self.assertTrue(holding(self.u))
        self.u[:,4]=3.
        self.assertFalse(holding(self.u))
        self.u[:,4]=5.
        self.assertTrue(holding(self.u))
    def test_P1_moving(self):
        self.u[0,1]=1e-6
        with self.assertRaises(ValueError):holding(self.u)
    def test_P1_async(self):
        self.u[1,4]=3
        with self.assertRaises(ValueError):holding(self.u)
    def test_P1_empty(self):
        for u in (self.u[:3],self.u*np.nan,self.u*0):
            with self.assertRaises(ValueError):holding(u)
    def test_P2_equal(self):
        self.assertEqual(select(self.rows),(.25,.25))
    def test_P2_tradeoff(self):
        self.rows[-1].update(hold=.2,wheel_rmse=9.)
        self.assertEqual(select(self.rows),(.25,8.))
    def test_P2_bad(self):
        for r in (self.rows[:-1],self.rows+self.rows[:1],[dict(self.rows[0],hold=np.nan)]+self.rows[1:],
                  [dict(self.rows[0],clip='D9')]+self.rows[1:]):
            with self.assertRaises(ValueError):select(r)
    def test_P3_fk(self):
        q=np.zeros((1,12))
        self.assertTrue(np.allclose(shape(q),[[[.3015,.27979,-.64],[.3015,-.27979,-.64],[-.3015,.27979,-.64],[-.3015,-.27979,-.64]]]))
    def test_P3_orthogonal(self):
        q=np.zeros((1,12))
        q[0,8:]=np.pi/2
        self.assertTrue(np.allclose(shape(q)[0,0],[-.0185,.27979,-.32]))
    def test_P3_common(self):
        x=np.array([[1.,2.,3.,4.]])
        np.testing.assert_allclose(center(x),center(x+5))
    def test_P3_trapezoid(self):
        t=np.arange(4,dtype=np.int64)*2000000
        result=travel(t,np.ones((4,4)))
        self.assertTrue(np.allclose(result,np.repeat((np.arange(4)*.002)[:,None],4,axis=1)))
    def test_P3_gap(self):
        t=np.array([0,5000000],dtype=np.int64)
        with self.assertRaises(ValueError):travel(t,np.ones((2,4)))
