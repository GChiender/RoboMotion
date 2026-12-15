import unittest
import numpy as np
from s2r_recheck import resist as r,support as s

class Resist(unittest.TestCase):
    def test_channels(self):
        self.assertTrue(callable(getattr(r,'modify',None)))
        orig=s.st._load(s.st.SOURCE)[1]['ref_j']
        p={}; bot,params=r.modify(orig,p,(2,.25,.5))
        np.testing.assert_array_equal(bot.model.dof_frictionloss[6:],np.tile([2,4.5,4.5,.25],4))
        np.testing.assert_array_equal(orig.model.dof_frictionloss[6:],np.tile([0,4.5,4.5,0],4))
        for i,n in enumerate(s.st.dyn.JOINTS):
            self.assertEqual(bot.model.actuator('motor_'+n).gainprm[0],.5 if i%4==3 else 1.)
        self.assertIs(params,p)
        self.assertEqual(bot.model.opt.impratio,3.)
        with self.assertRaises(ValueError):r.modify(orig,p,(3.5,1.,.5))
    def test_braking(self):
        self.assertTrue(callable(getattr(r,'force_rows',None)))
        orig=s.st._load(s.st.SOURCE)[1]['ref_j']
        self.assertEqual(len(r.force_rows(orig.model)),8)
        model=r.modify(orig,{},(2,.25,.5))[0].model
        self.assertEqual(len(r.force_rows(model)),16)
