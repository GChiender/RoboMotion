import gzip
import json
import os
from pathlib import Path
import unittest
import numpy as np

class Replay(unittest.TestCase):
    def test_R1_independent_real_windows(self):
        root = Path(os.environ.get('OLD', '../../轮式P30实机_20261210T053712Z'))
        self.assertTrue({'A.npz','B.npz','C.npz','D.npz'} <= {p.name for p in Path('samples').glob('*.npz')},'missing one or more recording windows A, B, C, D')
        new = Path('../新采集')
        for tag,src,n,m,c in [('A',root,5004,2001,325),('B',root/'repeat',3002,1201,198),
                              ('C',new,4001,1601,258),('D',new/'repeat',2000,800,129)]:
            with np.load('samples/'+tag+'.npz', allow_pickle=False) as d:
                data={k:d[k] for k in d.files}
            self.assertEqual(data['q'].shape,(n,16))
            self.assertEqual(data['raw_imu'].shape,(m,10))
            self.assertEqual(data['raw_target'].shape,(n,16,7))
            self.assertTrue(np.all(data['err_num']==0))
            self.assertTrue(np.all(data['state_num']==4096))
            self.assertTrue(np.all(data['raw_cmd']==0))
            self.assertEqual(data['send_ns'].dtype,np.int64)
            self.assertEqual(data['joint_names'].tolist(),[f'{l}_{k}_joint' for l in ('FL','RL','FR','RR') for k in ('hip','thigh','calf','foot')])
            for key in ['imu','target','cmd']:
                i=data[key+'_index']
                v=data[key+'_valid']
                self.assertTrue(np.all(i[v]>=0))
                self.assertTrue(np.all(data[key+'_age_ns'][v]>=0))
                self.assertTrue(np.all(data['raw_'+key+'_send_ns'][i[v]]<=data['send_ns'][v]))
                self.assertTrue(np.all(data['raw_'+key+'_mono_ns'][i[v]]<=data['mono_ns'][v]))
                np.testing.assert_array_equal(data['raw_'+key][i[v]],data[key][v])
                self.assertTrue(np.isnan(data[key][~v]).all())
            self.assertFalse(data['cmd_valid'][0])
            i=0
            raw_count={'imu':0,'target':0,'cmd':0}
            with gzip.open(src/'decoded.jsonl.gz') as stream:
                for line in stream:
                    rx,mono,k,x=json.loads(line)
                    if k=='latentos/joint_state':
                        idx=[x['joint_name'].index(name) for name in data['joint_names']]
                        self.assertEqual((data['send_ns'][i],data['mono_ns'][i],data['rx_ns'][i]),(x['send_time_ns'],mono,rx))
                        for f,key in [('position','q'),('velocity','dq'),('effort','tau'),('motor_temp','motor_temp'),('pcb_temp','pcb_temp'),('err_num','err_num'),('state_num','state_num'),('heart','heart')]:
                            self.assertEqual(data[key][i].tolist(),[x[f][j] for j in idx])
                        i+=1
                        continue
                    if k=='latentos/imu':
                        key='imu'
                        row=[x[f][c] for f,axes in [('acceleration','xyz'),('angular_velocity','xyz'),('quaternion','xyzw')] for c in axes]
                    elif k=='latentos/joint_command_mit':
                        key='target'
                        row=[[x[f][x['joint_name'].index(name)] for f in ['position','velocity','effort','stiffness','damping','max_effort','heart']] for name in data['joint_names']]
                    elif k=='latentos/mc/se2_velocity_command':
                        key='cmd'
                        row=[x['x'],x['y'],x['yaw']]
                    else:
                        continue
                    r=raw_count[key]
                    self.assertEqual(data['raw_'+key][r].tolist(),row)
                    self.assertEqual((data['raw_'+key+'_send_ns'][r],data['raw_'+key+'_mono_ns'][r],data['raw_'+key+'_rx_ns'][r]),(x['send_time_ns'],mono,rx))
                    raw_count[key]+=1
            self.assertEqual(i,n)
            self.assertEqual(raw_count,{'imu':m,'target':n,'cmd':c})

    def test_R2_policy_order(self):
        import yaml
        import hashlib
        cfg=Path('../主板文件/share/latentos_policy/robot/P30W/C0/HW0D3/locomotion')
        files=sorted(cfg.glob('*/policy.yaml'))
        self.assertEqual(len(files),6)
        self.assertTrue(Path('policy_order.json').is_file(),'missing policy_order.json')
        order=json.loads(Path('policy_order.json').read_text())
        for file in files:
            spec=yaml.safe_load(file.read_bytes())
            self.assertEqual(order['configs'][file.parent.name]['sha256'],hashlib.sha256(file.read_bytes()).hexdigest())
            self.assertEqual(order['joint_type'],spec['joint_type'])
            self.assertEqual(order['dt_s'],spec['dt'])
            self.assertEqual(spec['joint_names'],order['policy_joint_names'])
            for tag in 'ABCD':
                with np.load(f'samples/{tag}.npz',allow_pickle=False) as x:
                    self.assertEqual(x['joint_names'][order['indices']].tolist(),spec['joint_names'])
