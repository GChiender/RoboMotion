import math,unittest
import numpy as np
from s2r_mission import controller as c
class Action(unittest.TestCase):
    def test_expired(self):self.assertEqual(c.adjust([.1,0.,.3],.09,1,False),[0.,0.,0.])
    def test_no_spin(self):self.assertEqual(c.adjust([0.,0.,0.],.09,1,True),[0.,0.,0.])
    def test_turn_only(self):self.assertEqual(c.adjust([0.,0.,.5],.09,1,True),[0.,0.,.5])
    def test_clamp(self):self.assertEqual(c.adjust([.12,.03,.6],.09,4,True),[.12,.03,.65])
    def test_sign(self):self.assertAlmostEqual(c.adjust([.12,.03,.03],.09,1,True)[2],-.04)
    def test_ramp(self):self.assertAlmostEqual(c.adjust([.12,.03,.03],.11,1,True)[2],-.005)
    def test_boundaries(self):
        for a in [.120,.040,.035,.17]:
            self.assertEqual(c.adjust([.12,.03,.03],a,1,True),[.12,.03,.03])
    def test_bad_cmd(self):
        with self.assertRaises(ValueError):c.adjust([0.,math.inf,.1],.06,0,True)
    def test_bad_option(self):
        with self.assertRaises(ValueError):c.adjust([.2,0,0],.07,-1,True)
    def test_high(self):self.assertEqual(c.choose([0.,.4,.8,.6,-1]),2)
    def test_threshold(self):self.assertEqual(c.choose([0.,.4,.75,.6,-1]),0)
    def test_edge(self):self.assertEqual(c.choose([0.,.4,.751,.6,-1]),2)
    def test_unknown(self):self.assertEqual(c.choose([0.,.4,.751,.6,-1],False),0)
    def test_nan(self):self.assertEqual(c.choose([0.,np.nan,.9,.6,-1]),0)

class Policy(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(12).normal(0,1,(100,10))
        self.model=c.train(self.x,np.tile([4,1,4,6,4],(100,1)))
    def test_model(self):self.assertEqual(c.predict(self.model,self.x[0])[0],1)
    def test_ood(self):self.assertEqual(c.predict(self.model,100+self.x[0])[0],0)
    def test_invalid(self):
        with self.assertRaises(ValueError):c.train(self.x,np.ones((99,5)))
    def test_cut(self):
        p=c.Terminal(self.model)
        for i in range(12):p.tick(.85+i*.003,0.,0.,[1.,0.],0.,[.15,0.,0.],True)
        self.assertTrue(p.used)
        self.assertEqual(p.tick(.9,0.,0.,[1.,0.],0.,[.15,0.,0.],False),[0.,0.,0.])
        self.assertEqual(len(p.trace),0)
        self.assertFalse(p.used)
