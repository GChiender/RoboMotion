import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Tools/p30w_motion'))


class Metrics(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)/'pose.csv'

    def run_cli(self,*args):
        self.assertTrue((Path(__file__).resolve().parents[2]/'Tools/p30w_motion/measure_trials.py').exists(),
                        '缺少只读测量入口')
        import measure_trials as mod
        with contextlib.redirect_stdout(io.StringIO()) as report:
            code=mod.main(args)
        return code,json.loads(report.getvalue())

    def test_plan(self):
        code,p=self.run_cli('--plan')
        self.assertEqual(code,0)
        self.assertEqual([abs(n['angle_deg']) for n in p['rotations'] if n['angle_deg']>0],[10,15,30,60,90,180,360])
        self.assertEqual({n['angle_deg'] for n in p['rotations']},{d*v for d in (-1,1) for v in (10,15,30,60,90,180,360)})
        self.assertEqual({(n['side'],n['input_m_s']) for n in p['lateral']},
                         {(s,v) for s in ('左','右') for v in (.52,.57,.60,.70)})
        self.assertFalse(p['motion_enabled'])

    def pose(self,distance=1.0,issue=None):
        with self.path.open('w') as out:
            print('board_ns,x_m,y_m,yaw_deg,valid',file=out)
            for k in range(81):
                t=k/20
                if issue=='gap' and 24<k<32:continue
                amount=max(0,min(1,(t-1.)/2))
                angle=math.radians(127)
                x,y=amount*.04,amount*distance
                if k==80 and issue=='moving': x+=.2
                if k==40 and issue=='nan': y=math.nan
                if k==40 and issue=='overshoot':y=1.12
                ns=1_700_000_000_000_000_000+k*50_000_000
                if k==40 and issue=='duplicate':ns-=50_000_000
                print(ns,2+x*math.cos(angle)-y*math.sin(angle),3+x*math.sin(angle)+y*math.cos(angle),
                      127+amount*1.5,0 if k==34 and issue=='invalid' else 1,sep=',',file=out)

    def lateral(self,side='左'):
        return self.run_cli('--side',side,'--level','.57','--pose',str(self.path))

    def test_arbitrary_heading_both_sides(self):
        for side,d in [('左',1.),('右',-1.)]:
            self.pose(d)
            code,r=self.lateral(side)
            self.assertEqual(code,0,r)
            self.assertAlmostEqual(r['signed_lateral_m'],d)
            self.assertAlmostEqual(r['settled_error_m'],0)
            self.assertAlmostEqual(r['peak_abs_forward_m'],.04)
            self.assertAlmostEqual(r['middle_speed_m_s'],.5)
            self.assertAlmostEqual(r['first_1m_since_clip_s'],3)
            self.assertAlmostEqual(r['settled_yaw_change_deg'],1.5)
            self.assertFalse(r['command_verified'])

    def test_short_or_reversed_no_fake_completion(self):
        for d in (.5,-1.1):
            self.pose(d)
            code,r=self.lateral()
            self.assertEqual(code,0,r)
            self.assertIsNone(r['first_1m_since_clip_s'])
            self.assertIsNone(r['middle_speed_m_s'])
            self.assertAlmostEqual(r['settled_error_m'],d-1)

    def test_no_extrapolation_or_bridging(self):
        for bad in ('gap','moving','nan','duplicate','invalid'):
            self.pose(issue=bad)
            code,row=self.lateral()
            self.assertEqual(code,2,(bad,row))
            self.assertEqual(row['status'],'unavailable')
            self.assertNotIn('middle_speed_m_s',row)

    def test_series_order_and_missing(self):
        _,plan=self.run_cli('--plan')
        cases=plan["sequence"]
        self.assertEqual(len(cases),8)
        self.assertEqual([r["angle_deg"] for r in cases[:2]], [1080,-1080])
        self.assertEqual([r["signed_x_m"] for r in cases[2:]], [1,-1]*3)
        code,r=self.run_cli('--series',str(self.path.parent))
        self.assertEqual(code,2)
        self.assertTrue(all(q['status']=='missing' for q in r['trials']))
        self.assertEqual(list(self.path.parent.iterdir()),[])

    def test_forward_reverse(self):
        for d,sign in [('前',1),('后',-1)]:
            with self.path.open('w') as f:
                print('board_ns,x_m,y_m,yaw_deg,valid',file=f)
                for j in range(81):
                    u=max(0,min(1,(j-20)/40))
                    print(2_000_000_000+j*50_000_000,.03*u,sign*1.01*u,90,1,sep=',',file=f)
            code,r=self.run_cli('--straight',d,'--pose',str(self.path))
            self.assertEqual(code,0,r)
            self.assertAlmostEqual(r['signed_forward_m'],sign*1.01)
            self.assertAlmostEqual(r['peak_abs_lateral_m'],.03)
            self.assertAlmostEqual(r['settled_error_m'],.01)
            self.assertAlmostEqual(r['middle_speed_m_s'],.505)

    def test_series_real_codecs_and_overlap(self):
        import gzip
        from test_measure_yaw_trial import ImuData
        root=self.path.parent
        _,p=self.run_cli('--plan')
        for i,row in enumerate(p['sequence']):
            folder=root/row['folder']
            folder.mkdir()
            start=1_000_000_000+i*50_000_000_000
            if i < 2:
                sign=1 if i==0 else -1
                with gzip.open(folder/'raw.jsonl.gz','wt',compresslevel=1) as f:
                    for k in range(7441):
                        ns=start+k*5_000_000
                        imu=ImuData()
                        imu.fill_codec_metadata(ns)
                        imu.acceleration.z=9.81+.000001*k
                        imu.angular_velocity.z=math.radians(sign*30) if 120<=k<7320 else 0
                        yaw=sign*min(7200,max(k-120,0))*.15
                        imu.quaternion.w=math.cos(math.radians(yaw)/2)
                        imu.quaternion.z=math.sin(math.radians(yaw)/2)
                        print(json.dumps([ns,ns,'latentos/imu',imu.encode().hex()]),file=f)
            else:
                with (folder/'pose.csv').open('w') as f:
                    print('board_ns,x_m,y_m,yaw_deg,valid',file=f)
                    for j in range(81):
                        x=min(1,max(0,(j-20)/40))
                        print(start+j*50_000_000, x if i%2==0 else 1-x,0,0,1,sep=',',file=f)
        code,r=self.run_cli('--series',str(root))
        self.assertEqual(code,0,r)
        self.assertFalse(r['acceptance_verified'])
        self.assertAlmostEqual(r['trials'][0]['measured_deg'],1080.)
        self.assertAlmostEqual(r['trials'][1]['measured_deg'],-1080.)
        for row in r['trials'][2:]:
            self.assertAlmostEqual(row['settled_error_m'],0.)
        last=(root/p['sequence'][-1]['folder']/'pose.csv')
        last.write_bytes((root/p['sequence'][-2]['folder']/'pose.csv').read_bytes())
        code,r=self.run_cli('--series',str(root))
        self.assertEqual(code,2)
        self.assertEqual(r['trials'][-1]['status'],'unavailable')

    def test_turn_center_aligned(self):
        import measure_trials
        from unittest.mock import patch
        self.pose(.031)
        values=dict(status='available',start_board_ns=1_700_000_000_000_000_000,
                    end_board_ns=1_700_000_004_000_000_000)
        with patch('measure_yaw_trial.measure_yaw_trial',return_value=values):
            r=measure_trials.rotation(self.path,90,self.path)
            self.assertAlmostEqual(r['center']['peak_drift_m'],math.hypot(.031,.04))
            values["end_board_ns"]+=1_000_000_000
            with self.assertRaises(ValueError):
                measure_trials.rotation(self.path,90,self.path)
