import unittest
import numpy as np
from s2r_margin import rebuild as b


class TestTrigger(unittest.TestCase):
    @staticmethod
    def require(ok,why):
        if not ok:raise ValueError(why)

    def setUp(self):
        names=[f'{leg}_{part}_joint' for leg in ('FL','RL','FR','RR') for part in ('hip','thigh','calf','foot')]
        self.d=dict(joint_names=np.array(names),target_fields=np.array(
            ['position','velocity','effort','stiffness','damping','max_effort','heart']))
        for tag in ['','raw_imu_','raw_target_']:
            self.d[tag+'send_ns']=np.arange(256)*2_000_000
            self.d[tag+'mono_ns']=np.arange(256)*2_000_000+100
        self.d['raw_target']=np.zeros((256,16,7))
        self.d['raw_target'][:,3::4,4]=3.
        self.d['raw_target'][32::32,3::4,4]=5.
        self.d['raw_imu']=np.zeros((256,10))
        for k in ['q','dq','err_num','state_num']:self.d[k]=np.zeros((256,16))

    def test_unchanged_future(self):
        first=b.extract(self,self.d)
        self.d['raw_target'][128:,:,:][...,[0,2,3,5]]=1234.
        self.d['raw_imu'][128:]=987.
        self.d['dq'][128:]=254.
        new=b.extract(self,self.d)
        for i in (0,1):
            for k,value in first[i][0].items():
                self.assertTrue(b.cut.exact(value,new[i][0][k]))
        self.assertFalse(b.cut.exact(first[2][0]['state'],new[2][0]['state']))

    def test_late_packet(self):
        self.d['raw_imu_mono_ns']+=2_000_100
        first,strict=b.extract(self,self.d)[:2]
        self.assertEqual(first[1]['inputs']['imu']['last'],127)
        self.assertEqual(strict[1]['inputs']['imu']['last'],126)

    def test_trigger_speed(self):
        self.d['raw_target'][128,3,1]=.1
        with self.assertRaisesRegex(ValueError,'wheel switch'):b.extract(self,self.d)

    def test_axis_mismatch(self):
        self.d['joint_names']=self.d['joint_names'][::-1]
        with self.assertRaisesRegex(ValueError,'joint order'):b.extract(self,self.d)

    def test_broken_consensus(self):
        self.d['raw_target'][128,11,4]=3
        with self.assertRaisesRegex(ValueError,'wheel modes'):b.extract(self,self.d)

    def test_coverage(self):
        self.d['raw_target'][224,3::4,4]=3
        with self.assertRaisesRegex(ValueError,'switch count'):b.extract(self,self.d)
