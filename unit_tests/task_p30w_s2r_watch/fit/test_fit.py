import unittest
import numpy as np
from s2r_watch import fit_math as f

class Projection(unittest.TestCase):
    def test_plane(self):
        xy=np.array([[.6,.4],[.6,-.3],[-.5,.2],[-.49,-.41]])
        v=f.normal(xy)
        self.assertAlmostEqual(v@(xy@[2.,-3.]+1.),0.,12)
        self.assertAlmostEqual(abs(v).sum(),1.,12)
        self.assertGreater(v[0],0.)
    def test_degenerate(self):
        for xy in [np.ones((4,2)),np.zeros((3,2)),np.full((4,2),np.nan)]:
            with self.assertRaises(ValueError):f.normal(xy)

class Solve(unittest.TestCase):
    def test_orthogonal(self):
        result=f.identify([[1,0],[0,2],[0,0]],[3,4,0])
        self.assertEqual(result.get('rank'),2)
        self.assertEqual(result.get('condition'),1.)
        self.assertEqual(result.get('coef'),[3.,2.])
    def test_confounded(self):
        result=f.identify([[1,1],[0,0],[2,2]],[3,0,6])
        self.assertEqual(result.get('rank'),1)
        self.assertIsNone(result.get('condition'))
        self.assertIsNone(result.get('coef'))
    def test_scale_invariant(self):
        X=np.array([[1,0],[3,8],[4,1],[2,4.]])
        y=X@np.array([.24,-.45])
        a=f.identify(X,y)
        b=f.identify(X*[10,2000],y)
        self.assertAlmostEqual(a['condition'],b['condition'],12)
        np.testing.assert_allclose(np.array(b['coef'])*[10,2000],[.24,-.45])
    def test_missing(self):
        for X,y in [([[np.nan,0],[0,1]],[2,3]),([[1,1],[2,3]],[1]),([[1,1]],[1])]:
            with self.assertRaises(ValueError):f.identify(X,y)

class Kinematic(unittest.TestCase):
    def test_leg_order_and_reference(self):
        from s2r_watch.fit_support import p,fit_model,static
        import copy
        m=p.s.world().world.model
        base=static.Geometry(m)
        original=m.qpos0.copy()
        np.testing.assert_array_equal(original[9::4],0.)
        c=copy.copy(m)
        offset=np.array([.007,-.003,.012,-.009])
        fit_model(c,'calf',None,offset)
        test=static.Geometry(c)
        q=np.tile([0.,.83,-1.58,0.],4)
        fixed=q.copy();fixed[2::4]-=offset[[0,2,1,3]]
        for actual,expected in zip(test(q),base(fixed),strict=True):
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(m.qpos0,original)
        np.testing.assert_array_equal(c.qpos0[7::4],original[7::4])
    def test_failed_config(self):
        from s2r_watch.fit_support import fit_model
        with self.assertRaises(ValueError):fit_model(None,'missing',None,None)
