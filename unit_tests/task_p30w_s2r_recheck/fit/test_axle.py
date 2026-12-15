import unittest
import numpy as np
from s2r_recheck import axle as a,support as s

class Front(unittest.TestCase):
    def test_limited(self):
        self.assertTrue(callable(getattr(a,'front',None)))
        c,b=s.st._load(s.st.SOURCE)
        params=c['effective_parameters']
        m,v=a.front(b['ref_j'],params,(2,.5,2.5))
        np.testing.assert_array_equal(m.model.dof_frictionloss[6::4],[2,0,2,0])
        np.testing.assert_array_equal(m.model.dof_frictionloss[9::4],[2.5]*4)
        self.assertEqual(v['FR_hip_joint']['extra_damping_nm_s_rad'],.5)
        self.assertEqual(v['RR_hip_joint']['extra_damping_nm_s_rad'],0)
        self.assertEqual(params['FR_hip_joint']['extra_damping_nm_s_rad'],0)
        with self.assertRaises(ValueError):a.front(b['ref_j'],params,(2,2,2.5))
