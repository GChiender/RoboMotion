import unittest
import numpy as np
from s2r_contact.policy_clock import full_request, choose
from s2r_contact.policy import MS


class Profile(unittest.TestCase):
    def test_no_lookahead(self):
        seq=np.arange(0,100)*10*MS
        req=np.ones((len(seq),3))
        x=dict(cmd_board_ns=seq,cmd=req)
        sampled=full_request(x,seq[5:]+MS,1450)
        self.assertEqual(sampled.shape,(95,3))
        req[6:]=3.
        np.testing.assert_array_equal(full_request(x,seq[5:]+MS,1450)[:2],sampled[:2])

    def test_choose(self):
        variants=[dict(guard_us=1400,active_hits=13),dict(guard_us=1450,active_hits=13)]
        self.assertEqual(choose(variants,np.array([1398,1476])),1450)

