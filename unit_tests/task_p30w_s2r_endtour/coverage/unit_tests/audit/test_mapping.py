import unittest
from audit import pair, logical_edges

class Maps(unittest.TestCase):
    def test_pair(self):
        r=dict(camera='video2',epoch='1',sequence='4',offset_bytes='33',length_bytes='100',board_unix_ns='1234',
               imu_board_ns='983', imu_minus_frame_ns='-251',line_1based='2',raw_file='raw1',status='matched',
               parent_status='matched_host_jitter',direct_status='matched',source='directed')
        values={('video2',1,4):(33,100,1234,'imu_gap')}
        self.assertEqual(pair(r,values),('video2','imu_gap','directed','matched',251))
        for delta in ({'imu_minus_frame_ns':'-250'}, {'line_1based':'0'}, {'length_bytes':'101'}, {'direct_status':'imu_gap'}):
            with self.assertRaises(ValueError):pair({**r,**delta},values)
    def test_duplicate(self):
        values={'C160_walk':[(1,2,3)],'CT443_walk':[(1,2,3)],'C396_walk':[(1,2,3)],'CT1390_walk':[(1,2,3)]}
        self.assertEqual(len(logical_edges(values)),2)
        values['CT443_walk']=[(1,2,4)]
        with self.assertRaises(ValueError):logical_edges(values)
