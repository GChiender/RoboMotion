import unittest
from s2r_recheck import support as s,diagonal as d
import numpy as np
class Balance(unittest.TestCase):
    def test_diagonal(self):
        self.assertTrue(callable(getattr(d,'modify',None)))
        c,b=s.st._load(s.st.SOURCE)
        x=b['ref_j']
        bot=d.modify(x,(4.,.012));m=bot.model
        self.assertAlmostEqual(m.body_mass.sum()-x.model.body_mass.sum(),4.)
        np.testing.assert_allclose(m.qpos0[9::4],[.012,-.012,-.012,.012])
        np.testing.assert_array_equal(m.body_inertia,x.model.body_inertia)
        np.testing.assert_array_equal(m.qpos0[7::4],x.model.qpos0[7::4])
        with self.assertRaises(ValueError):d.modify(x,(12.,.012))
