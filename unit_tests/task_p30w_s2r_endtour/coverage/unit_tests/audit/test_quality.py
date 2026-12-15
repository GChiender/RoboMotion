import unittest
from quality import grade
class Quality(unittest.TestCase):
    def test_retain(self):
        self.assertEqual(grade('matched',None,0,1_000_000),'strict')
        self.assertEqual(grade('imu_gap','native_adjacent_host_jitter',0,2_501_792),'jitter')
    def test_omit(self):
        for status,verdict,frozen,dt in [
            ('matched',None,1,5),
            ('matched',None,0,None),
            ('imu_gap','native_adjacent_host_jitter',0,-3_000_001),
            ('imu_gap','board_interval_outside_nominal',0,27),
            ('pending',None,0,6)]:
            self.assertEqual(grade(status,verdict,frozen,dt),'omit')
