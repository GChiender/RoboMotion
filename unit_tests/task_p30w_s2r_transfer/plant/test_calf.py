import unittest
import numpy as np
from s2r_transfer import calf,touch,stand
class Calf(unittest.TestCase):
    def test_only_front(self):
        self.assertTrue(callable(getattr(calf,'change',None)))
        bot=stand._load(stand.SOURCE)[1]['ref_j']
        for p in [(1.5,.999),(4.5,.90)]:
            m=calf.change(bot,p).model
            idx=np.flatnonzero((m.dof_frictionloss!=bot.model.dof_frictionloss)|
                               (m.dof_solimp!=bot.model.dof_solimp).any(axis=1))
            self.assertEqual({m.joint(m.dof_jntid[i]).name for i in idx},{'FL_calf_joint','FR_calf_joint'})
            np.testing.assert_array_equal(m.geom_solref,touch.leg_only(bot,(.055,1.)).model.geom_solref)
        with self.assertRaises(ValueError):calf.change(bot,(0.,.8))
