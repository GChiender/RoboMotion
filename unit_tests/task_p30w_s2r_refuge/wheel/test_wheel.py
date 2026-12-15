from types import SimpleNamespace
import unittest
import numpy as np
from s2r_refuge import wheel_math as w

class WheelLoss(unittest.TestCase):
    def setUp(self):
        self.m=SimpleNamespace(dof_solref=np.tile([.02,1.],(8,1)),
            dof_solimp=np.tile([.9,.95,.001,.5,2.],(8,1)),dof_frictionloss=np.full(8,1.5))
        self.ids=np.array([0,2,4,6])
    def test_grid(self):
        self.assertEqual((w.GRID[0],len(set(w.GRID))),((20,.9),11))
    def test_only_wheels(self):
        w.set_loss(self.m,self.ids,(5,.99))
        np.testing.assert_array_equal(self.m.dof_solref[:,0],[.005,.02]*4)
        np.testing.assert_array_equal(self.m.dof_solimp[:,1],[.99,.95]*4)
        np.testing.assert_array_equal(self.m.dof_solimp[:,0],[.99,.9]*4)
    def test_wrong_model(self):
        self.m.dof_frictionloss[2]=0
        with self.assertRaises(ValueError):w.set_loss(self.m,self.ids,(20,.9))
    def test_bad_ids(self):
        with self.assertRaises(ValueError):w.set_loss(self.m,[1,1,2,4],(20,.9))
    def test_unlisted(self):
        with self.assertRaises(ValueError):w.set_loss(self.m,self.ids,(20,1))

class Sort(unittest.TestCase):
    def setUp(self):
        self.cases=['D1L','D1R','CL2','CR1']
        self.r=[dict(case=k,slot=i,wheel=1.,given=0,group='dev')
                for k in self.cases for i in range(len(w.GRID))]
    def test_tie(self):
        self.assertEqual(w.choose(self.r,self.cases),0)
    def test_change(self):
        self.r[-1]['wheel']=.01
        self.assertEqual(w.choose(self.r,self.cases),len(w.GRID)-1)
    def test_duplicate(self):
        with self.assertRaises(ValueError):w.choose(self.r+self.r,self.cases)
    def test_missing(self):
        with self.assertRaises(ValueError):w.choose(self.r[1:],self.cases)
    def test_review(self):
        self.r[-1]['group']='review'
        with self.assertRaises(ValueError):w.choose(self.r,self.cases)
    def test_future(self):
        self.r[0]['given']=1
        with self.assertRaises(ValueError):w.choose(self.r,self.cases)
    def test_infinite(self):
        self.r[1]['wheel']=np.inf
        with self.assertRaises(ValueError):w.choose(self.r,self.cases)

class Signal(unittest.TestCase):
    def test_power(self):
        t=np.arange(100)*.002
        x=3+np.sin(2*np.pi*20*t)+2*np.cos(2*np.pi*60*t)+4*(-1.)**np.arange(100)
        np.testing.assert_allclose(w.bands(x,-x),[-9,-.5,-2,-16],atol=1e-10)
    def test_short(self):
        with self.assertRaises(ValueError):w.bands(np.zeros(99),np.zeros(99))
    def test_trap(self):
        t=np.array([1,3,5])*1000000
        np.testing.assert_allclose(w.position(t,np.array([0.,1.,2.]),np.array([0.,2.,4.])),[2,.008])
    def test_clipped(self):
        self.assertIsNone(w.position(np.array([1,3,5])*1000000,np.array([0.,12.49,2.]),np.ones(3)))
    def test_gap(self):
        with self.assertRaises(ValueError):w.position(np.array([1,3,8])*1000000,np.ones(3),np.ones(3))
    def test_cos(self):
        self.assertAlmostEqual(w.cosine(np.array([1,0]),np.array([0,1])),0)
