import numpy as np
import unittest
from s2r_contact.policy_closed import cycle, bare


class TestClosed(unittest.TestCase):
    def test_strip(self):
        obs=bare(dict(state='do not use',imu='do not use',cmd=1,cmd_board_ns=2,target=3))
        self.assertEqual(obs,dict(cmd=1,cmd_board_ns=2))

    def test_switch(self):
        v=np.zeros((9,3))
        v[3:7,1]=.4
        m,f=cycle(v)
        np.testing.assert_array_equal(np.where(f)[0],[0,2,3,5,7])
        np.testing.assert_array_equal(np.where(m)[0],[3,4,5,6])
