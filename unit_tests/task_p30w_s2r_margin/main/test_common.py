import unittest,numpy as np
from s2r_margin.common import Straight
class TestCommon(unittest.TestCase):
    def test_no_directed_yaw(self):
        ctrl=Straight('ramp')
        u=np.zeros((16,6));u[-4:,4:]=[12,60]
        for i in range(50):
            ctrl.observe(0,0,.003*i,(0.,0.),0.)
            np.testing.assert_array_equal(ctrl.apply(np.zeros(3),np.full(4,13),np.zeros(4),u),u)
        for i in range(50):
            ctrl.observe(.045,0,.1,(0.,0.),0.)
            out=ctrl.apply(np.zeros(3),np.full(4,13),np.full(4,.05),u)
            self.assertEqual(np.ptp(out[-4:,2]),0.)
        self.assertLess(out[-1,2],0.)
