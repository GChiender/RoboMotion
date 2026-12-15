import unittest
import numpy as np
from s2r_transfer import fit_sit as m
from s2r_transfer.stand import _load,SOURCE
class Surfaces(unittest.TestCase):
    def test_pure(self):
        self.assertTrue(callable(m.change))
        bot=_load(SOURCE)[1]['ref_j']
        before=bot.model.geom_solref.copy()
        other=m.change(bot,(1.,.01,.55))
        np.testing.assert_array_equal(before,bot.model.geom_solref)
        np.testing.assert_array_equal(other.model.geom_solref[:,0],.01)
        self.assertEqual(other.model.geom('floor').friction[0],.5)
        self.assertEqual(other.model.geom('FL_foot_0').friction[0],.55)
        with self.assertRaises(ValueError):m.change(bot,(1.,.003,.7))
    def test_objective(self):
        self.assertTrue(callable(m.rank))
        x=dict(leg_rad=[.01]*12,wheel_rad_s=[.15]*4,gyro_rad_s=[.05]*3,gravity_rmse_deg=1.,gravity_max_deg=3.)
        obj=m.rank([dict(depth_mm=10,scores=dict(sit=x,release=x))])
        self.assertEqual(obj[0:2],(0,1.))
        y=dict(x,leg_rad=[.03]*12)
        self.assertEqual(m.rank([dict(depth_mm=10,scores=dict(sit=y,release=x))])[0:2],(1,1.5))
        self.assertIsNone(m.rank([dict(depth_mm=10.1,scores=dict(sit=y,release=x))]))
