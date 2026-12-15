import gzip
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from export import align, unpack, convert, values, NAMES, STATE


def full_state(ts):
    x = {'joint_num':16, 'joint_name':NAMES[::-1], 'schema_version':1, 'send_time_ns':ts}
    for key in STATE:
        x[key]=list(range(16))
    return x


class Edge(unittest.TestCase):
    def test_U1_missing_equal_stale_future_and_late_arrival(self):
        s=np.array([[10,10,10,1],[17,17,20,3],[30,30,30,9]])
        t=np.array([[9,9,9,0],[10,10,10,2],[15,15,15,2],[16,16,16,2],[18,18,18,2],[20,20,20,4],[30,30,30,8]])
        idx,age,valid=align(t,s,5)
        self.assertEqual(idx.tolist(),[-1,0,0,0,0,1,1])
        self.assertEqual(age.tolist(),[-1,0,5,6,8,3,13])
        self.assertEqual(valid.tolist(),[False,True,True,False,False,True,False])

    def test_U1_reject_future_send_even_if_received(self):
        s=np.array([[17,22,22,1]])
        t=np.array([[16,23,23,2]])
        self.assertFalse(align(t,s,10)[2][0])

    def test_U2_reorder_reject_duplicate_names(self):
        x=full_state(10)
        self.assertEqual([a[0] for a in values('state',x)],list(reversed(range(16))))
        x['joint_name'][0]=x['joint_name'][1]
        with self.assertRaisesRegex(ValueError,'unique'):
            values('state',x)

    def test_U2_bad_times_and_measurements(self):
        for tx,mono in [(3,4),(4,6),(5,2)]:
            with self.assertRaisesRegex(ValueError,'time'):
                unpack([(4,4,4,0,[1,2,3]),(tx,6,mono,1,[0,0,0])],'cmd')
        with self.assertRaisesRegex(ValueError,'non-finite'):
            unpack([(4,4,4,0,[np.nan,2,3])],'cmd')

    def test_U3_reset_at_input_boundaries(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            for tag,ts in [('a',10),('b',12)]:
                file=Path(d)/(tag+'.gz')
                with gzip.open(file,'wt') as f:
                    if tag=='a':
                        x={'send_time_ns':9,'schema_version':1,'x':1,'y':0,'yaw':0}
                        print(json.dumps([9,9,'latentos/mc/se2_velocity_command',x]),file=f)
                    print(json.dumps([ts,ts,'latentos/joint_state',full_state(ts)]),file=f)
                data=convert(file)
                self.assertEqual(data['cmd_valid'][0],tag=='a')
                self.assertTrue(data['sequence_start'][0])
                self.assertTrue(np.isnan(data['imu']).all())
                self.assertTrue(np.isnan(data['target']).all())
                self.assertEqual(data['raw_target'].shape,(0,16,7))
