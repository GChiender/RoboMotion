import unittest
import numpy as np
from s2r_rgb import terrain as t
from s2r_cycle.rooms import scenes,body,integrate

class Surface(unittest.TestCase):
    def test_contact(self):
        self.assertTrue(callable(t.surface))
        w,_=body.install(scenes()[0])
        base=w.model.geom_friction.copy()
        with self.assertRaises(ValueError):t.surface(w,-1.)
        ids=t.surface(w,.20)
        self.assertEqual(len(ids),4)
        np.testing.assert_array_equal(w.model.geom_friction[:,1:],base[:,1:])
        w.actor=body.PatrolModes(w)
        for _ in range(80):integrate(w,np.zeros(3))
        self.assertEqual(t.validate_contact(w,.20,ids),set(ids))
        with self.assertRaises(ValueError):t.validate_contact(w,.5,ids)
    def test_baseline(self):
        self.assertTrue(callable(t.surface))
        w,_=body.install(scenes()[1])
        base=w.model.geom_friction.copy()
        t.surface(w,.70)
        np.testing.assert_array_equal(w.model.geom_friction,base)
