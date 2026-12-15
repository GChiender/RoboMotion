import unittest
import numpy as np
from s2r_transfer import touch
from s2r_transfer.stand import _load,SOURCE
class Touch(unittest.TestCase):
    def test_targets(self):
        self.assertTrue(callable(touch.leg_only))
        bot=_load(SOURCE)[1]['ref_j']
        m=touch.leg_only(bot,(.045,1.5)).model
        changed=np.where((m.geom_solref!=bot.model.geom_solref).any(axis=1))[0]
        self.assertEqual({m.geom(i).name for i in changed},{n+'_thigh_1' for n in ('FL','RL','FR','RR')})
        np.testing.assert_array_equal(m.geom_friction,bot.model.geom_friction)
        with self.assertRaises(ValueError):touch.leg_only(bot,(.4,1.5))
