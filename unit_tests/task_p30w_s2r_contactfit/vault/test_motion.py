import numpy as np,unittest
from s2r_contactfit.vault_motion import choose
class Prefix(unittest.TestCase):
    def setUp(self):
        t=np.arange(7,dtype=np.int64)*2+1
        self.v=dict(send_ns=t,all_valid=np.ones(7,dtype=bool),imu_index=np.arange(7),target_index=np.arange(7),
                    raw_imu_send_ns=t-1,raw_target_send_ns=t-1)
    def test_nominal(self):self.assertEqual(choose(self.v,2,4),1)
    def test_unobserved(self):
        self.v['all_valid'][2]=False
        self.assertEqual(choose(self.v,1,4),3)
    def test_initial_pending(self):
        self.v['target_index'][1]=0
        self.assertEqual(choose(self.v,2,4),2)
    def test_end(self):
        with self.assertRaises(ValueError):choose(self.v,11,4)
