import numpy as np,unittest
from s2r_wheelphase.speed_math import hypotheses
class Select(unittest.TestCase):
    def setUp(self):
        self.h=np.array([[.006,.012,.001,.004]])
        self.edge=np.array([[[.5,.7],[.5,.7],[.01,0.],[.05,0.]]])
        self.v={k:self.edge.copy() for k in ['edge','centre','no_leg','no_gyro','wheel']}
    def calc(self):return hypotheses(self.h,self.v)
    def test_low(self):
        est,mask,_=self.calc()
        np.testing.assert_equal(mask,[[True,False,True,True]])
        np.testing.assert_allclose(est['low'],[[.56/3,.7/3]])
    def test_mid(self):
        self.v['centre']+=3
        np.testing.assert_allclose(self.calc()[0]['mid'],[[3.275,3.35]])
    def test_lowest(self):
        np.testing.assert_allclose(self.calc()[0]['lowest'],[[.01,0]])
    def test_two(self):
        np.testing.assert_allclose(self.calc()[0]['two'],[[.03,0]])
    def test_free_pair(self):
        # A pair off the ground can be perfectly consistent.
        np.testing.assert_allclose(self.calc()[0]['pair'],[[.5,.7]])
    def test_low_pair(self):
        est,_,d=self.calc()
        np.testing.assert_allclose(est['screened'],[[.03,0]])
        self.assertAlmostEqual(d[0],.04)
    def test_lost(self):
        self.h[:]=[.0061,.012,.001,.007]
        self.assertTrue(np.isnan(self.calc()[0]['screened']).all())
    def test_boundary(self):
        self.v['edge'][0,2:]=[[.0,0],[.1,0]]
        np.testing.assert_allclose(self.calc()[0]['screened'],[[.05,0.]])
    def test_bad_pair(self):
        self.v['edge'][0,3,0]=.1101
        self.assertTrue(np.isnan(self.calc()[0]['screened']).all())
    def test_unobservable(self):
        self.v['edge']+=.6
        np.testing.assert_allclose(self.calc()[0]['screened'],[[.63,.60]])
        self.assertAlmostEqual(self.calc()[2][0],.04)
    def test_omit(self):
        for k in ['wheel','no_gyro','no_leg']:
            self.v[k]+=1
            np.testing.assert_allclose(self.calc()[0][k],[[1+.56/3,1+.7/3]])
    def test_no_finite(self):
        self.v['centre'][0,0,0]=np.nan
        with self.assertRaises(ValueError):self.calc()
    def test_height(self):
        self.h[0,1]=np.inf
        with self.assertRaises(ValueError):self.calc()
    def test_order(self):
        self.v['wheel']=np.zeros((1,2,4))
        with self.assertRaises(ValueError):self.calc()
