import unittest
from types import SimpleNamespace
import numpy as np
from s2r_vantage import contact_grid as c


class Sliding(unittest.TestCase):
    def setUp(self):
        self.m=SimpleNamespace(geom_friction=np.array([[.5,.5,.0001]]+[[.7,.7,.0001]]*6))
    def test_reduced(self):
        result=c.effective(self.m,[1,2,3,6],.5)
        np.testing.assert_array_equal(result,[.5]*4)
        np.testing.assert_array_equal(self.m.geom_friction[[4,5],0],[.7,.7])
    def test_raise(self):
        result=c.effective(self.m,[1,2,3,5],.9)
        np.testing.assert_array_equal(result,[.9]*4)
        np.testing.assert_array_equal(self.m.geom_friction[:,1],[.5]+[.7]*6)
    def test_floor_bound(self):
        with self.assertRaises(ValueError):c.effective(self.m,[1,2,3,4],.3)
    def test_duplicated(self):
        with self.assertRaises(ValueError):c.effective(self.m,[2,2,3,4],.7)


class Ranking(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(case=case,group='dev',mu=mu,friction=f,given=0,wheel=1.,clip=0)
                   for case in 'ab' for mu,f in c.GRID]
    def test_equal(self):
        self.assertEqual(c.best(self.rows,'ab'),c.BASE)
    def test_weight(self):
        self.rows[1]['wheel']=.02
        self.assertEqual(c.best(self.rows,'ab'),c.GRID[1])
    def test_duplicate(self):
        with self.assertRaises(ValueError):c.best(self.rows[:-1]+self.rows[:1],'ab')
    def test_invalid(self):
        for change in (dict(group='review'),dict(given=1),dict(clip=1),dict(wheel=np.nan)):
            with self.assertRaises(ValueError):c.best(self.rows[:-1]+[self.rows[-1]|change],'ab')


class Contrast(unittest.TestCase):
    def test_parallel(self):
        z=c.shape([1,-1],[-2,2])
        self.assertEqual(z['rank'],1)
        self.assertAlmostEqual(z['cosine'],-1.)
        self.assertIsNone(z['condition'])
    def test_orthogonal(self):
        z=c.shape([1,-1],[2,2])
        self.assertEqual(z['rank'],2)
        self.assertAlmostEqual(z['condition'],2.)
        self.assertAlmostEqual(z['cosine'],0.)
    def test_zero(self):
        z=c.shape([0.,0.],[0.,0.])
        self.assertEqual(z['rank'],0)
        self.assertIsNone(z['condition'])
    def test_utilization(self):
        self.assertAlmostEqual(c.cone([10,3,4],.5),1.)
    def test_too_large(self):
        with self.assertRaises(ValueError):c.cone([10,4,4],.5)


class Sensitivity(unittest.TestCase):
    def test_decoupled(self):
        y={(m,f):np.array([3*m+2*f,1-f]) for m,f in c.GRID}
        for dm,df in ((.1,.25),(.2,.75)):
            a,b=c.matrix(y,dm,df)
            np.testing.assert_allclose(a,[.3,0.],atol=1e-12)
            np.testing.assert_allclose(b,[.5,-.25])
            np.testing.assert_allclose(c.interaction(y,.5),0.,atol=1e-12)
    def test_coupled(self):
        y={(m,f):np.array([m*f]) for m,f in c.GRID}
        np.testing.assert_allclose(c.interaction(y,.9),[-.3])
    def test_bad_step(self):
        y={(m,f):np.array([m*f]) for m,f in c.GRID}
        with self.assertRaises(ValueError):c.matrix(y,.2,.5)


class Bounds(unittest.TestCase):
    def test_forward(self):
        low,high=c.expanded(3.,2.,1.,10.,.9,1.1,1.5)
        self.assertAlmostEqual(low,3.-.18-2.10)
        self.assertAlmostEqual(high,3.-1.90+1.+1.5)
    def test_backward(self):
        low,high=c.expanded(-3.,-2.,-1.,-10.,-1.1,-.9,.75)
        self.assertAlmostEqual(low,-3.+1.90-1.-.75)
        self.assertAlmostEqual(high,-3.+.18+2.10)
    def test_invalid_interval(self):
        with self.assertRaises(ValueError):c.expanded(3.,2.,1.,10.,1.1,.9,1.5)
    def test_separate(self):
        modes=c.settings()
        self.assertEqual(len(set(modes)),16)
        self.assertEqual([x[:2] for x in modes if x[-1]==3],list(c.GRID))
        self.assertTrue(all(x[:2]==c.BASE for x in modes[12:]))
