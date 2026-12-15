import unittest
import numpy as np
from s2r_recheck import support as s

class Wheels(unittest.TestCase):
    def test_wheel_only(self):
        self.assertTrue(callable(getattr(s,'modify',None)))
        orig=s.st._load(s.st.SOURCE)[1]['ref_j']
        changes=s.modify(orig,(3,.015,.55)).model
        self.assertEqual(orig.model.opt.impratio,100)
        self.assertEqual(changes.opt.impratio,3)
        for g in range(orig.model.ngeom):
            x,y=orig.model.geom(g),changes.geom(g)
            if x.name.endswith('_foot_0'):
                self.assertEqual(y.friction[0],.55)
                self.assertAlmostEqual((y.solref[0]+.005)/2,.015)
            else:
                np.testing.assert_array_equal(x.solref,y.solref)
                np.testing.assert_array_equal(x.friction,y.friction)
        with self.assertRaises(ValueError):s.modify(orig,(0,.01,.55))
    def test_width(self):
        self.assertTrue(callable(getattr(s,'width',None)))
        model=s.st._load(s.st.SOURCE)[1]['ref_j'].model
        q=model.qpos0[7:].copy()
        value=s.width(model,np.array([q,q]))
        np.testing.assert_allclose(value,[[.5596,.5596]]*2,atol=.002)
        with self.assertRaises(ValueError):s.width(model,np.zeros((10,15)))
    def test_rank(self):
        self.assertTrue(callable(getattr(s,'rank',None)))
        row=dict(depth_mm=10.001)
        self.assertIsNone(s.rank([row]))
        with self.assertRaises(ValueError):s.rank([])
