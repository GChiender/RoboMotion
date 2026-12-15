"""Independent consumer checks on frozen result files."""
import json,csv,hashlib,itertools
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parent
D=ROOT/'正式'
EARLY=ROOT.parents[1]/'task_p30w_s2r_blind/rear/正式/几何'
AXLE=ROOT.parents[1]/'task_p30w_s2r_impact/axle/正式'

def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()

class Support(unittest.TestCase):
    def test_files(self):
        receipts=json.loads((D/'回执.json').read_text())
        self.assertEqual(receipts['rollouts'],192)
        for name,expected in receipts['files'].items():self.assertEqual(digest(D/name),expected)
        code=json.loads((D/'静态映射.json').read_text())['code']
        for fn,expected in code.items():
            self.assertEqual(digest(ROOT.parents[2]/'Tools/p30w_motion/s2r_watch'/fn),expected)

    def test_surface(self):
        a=rows('板时轮底')
        self.assertEqual(len(a),5041)
        self.assertEqual(len(set((r['group'],r['case'],r['ns'])for r in a)),len(a))
        self.assertEqual(sum(r['group']=='A'for r in a),3386)
        self.assertEqual(sum(r['group']=='cross'for r in a),1557)
        self.assertEqual(sum(r['group']=='dev'for r in a),52)
        self.assertEqual(sum(r['group']=='review'for r in a),46)
        for r in a:
            self.assertAlmostEqual(float(r['delta_mm']),float(r['radius_error_mm'])-float(r['calf_error_mm']),12)

    def test_cross_session(self):
        vals=[r for r in rows('跨动作')if r['phase']=='sit'and float(r['cut_N'])==35]
        self.assertEqual(len(vals),8)
        for r in vals:
            self.assertEqual(float(r['measured_mm'])>0,r['group']=='cross')
            self.assertGreater(float(r['cmd6_mm']),0)
            self.assertAlmostEqual(float(r['cmd6_mm'])+float(r['track6_mm']),float(r['measured_mm']),12)
            if r['group']=='cross':self.assertGreater(float(r['A0_rmse_mm']),float(r['radius_rmse_mm']))

    def test_condition(self):
        a=rows('板时轮底')
        z=rows('可辨识性')
        self.assertEqual(len(z),37)
        for group,cut in [('dev',0),('review',0),('A',35)]:
            vals=[r for r in a if r['group']==group and (not cut or float(r['force_min_N'])>=cut and float(r['other_min_mm'])>0)]
            target=next(t for t in z if t['panel']==group and not t['omit'] and float(t['cut_N'])==cut)
            def matrix(entries):return [[float(r[n])for n in ('radius_mm','calf_mm','observed_mm')]for r in entries]
            if cut:allrows=np.array(matrix(vals))
            else:allrows=np.array([np.mean(matrix([r for r in vals if r['case']==name]),axis=0)for name in sorted(set(r['case']for r in vals))])
            X=allrows[:,:2];y=allrows[:,2]
            self.assertEqual(len(X),int(target['used']))
            self.assertAlmostEqual(np.linalg.cond(X/np.linalg.norm(X,axis=0)),float(target['condition']),8)
            np.testing.assert_allclose(np.linalg.lstsq(X,y,rcond=None)[0],[float(target[n])for n in ('radius_coef','calf_coef')],atol=1e-8)

class Motion(unittest.TestCase):
    def test_complete_matrix(self):
        labels={'D1L','D1R','D2L','D2R','CL2','CL3','CR1','CR2'}
        a=rows('转向对照');b=rows('转向逐轴')
        keys={(r['case'],r['model'],r['part'],r['pose'],r['given'])for r in a}
        self.assertEqual(keys,set(itertools.product(labels,['m57','a54'],['original','radius','calf'],['full','acc'],'01')))
        self.assertEqual(len(a),192);self.assertEqual(len(b),3648)
        self.assertTrue(all(r['first']=='1'and r['later']=='0' for r in a))
        self.assertEqual(len(rows('组间')),48)
    def test_old_traces(self):
        for k in ('D2L','CR1'):
            with np.load(D/(k+'.npz'))as z,np.load(EARLY/(k+'.npz'))as old:
                for branch in ('m57','a54','a54_given','m57_given'):
                    for sign,arm in enumerate(('original','radius')):
                        for column in ('dense','loads','commands','tape'):
                            np.testing.assert_array_equal(z[f'{branch}_{arm}_full_{column}'],old[f'{branch}_{sign}_{column}'])
                    if branch.endswith('_given'):
                        np.testing.assert_array_equal(z[f'{branch}_calf_acc_tape'],old[f'{branch}_0_tape'])
                    else:
                        self.assertGreater(abs(z[f'{branch}_calf_acc_tape']-z[f'{branch}_given_calf_acc_tape']).max(),.001)
    def test_measured(self):
        for k in ('D2L','CL3'):
            sub=[r for r in rows('转向对照')if r['case']==k and r['model']=='a54']
            with np.load(D/(k+'.npz'))as z,np.load(AXLE/'review'/(k+'_measured.npz'))as x:
                for r in sub:
                    prefix='a54'+('_given' if r['given']=='1' else '')+'_'+r['part']+'_'+r['pose']
                    t=x['state_ns'];u=x['imu_ns']
                    dense=z[prefix+'_dense'];sim=np.arange(401)*500000
                    rl=np.interp(t,sim,dense[:,40])-x['state'][:,14,1]
                    wz=np.interp(u,sim,dense[:,9])-x['imu'][:,5]
                    subset=(t>50000000)&(t<=80000000)
                    self.assertAlmostEqual(np.sqrt(np.mean(rl[subset]**2)),float(r['RL50']),10)
                    self.assertAlmostEqual(np.sqrt(np.mean(wz**2)),float(r['wz']),10)

class HipReference(unittest.TestCase):
    def test_readback(self):
        obj=json.loads((D/'髋轴复核.json').read_text())
        self.assertEqual(digest(D/'髋轴复核.csv'),obj['file'])
        self.assertEqual(digest(ROOT/'check_hip.py'),obj['code'])
        self.assertEqual(digest(D/'板时轮底.csv'),obj['source'])
        self.assertTrue(all(obj['hip_rad']))
    def test_setting_dependent(self):
        vals=[r for r in rows('髋轴复核')if r['phase']=='sit']
        self.assertEqual(len(vals),8)
        for r in vals:
            self.assertLess(float(r['empty_hip_mm']),0.)
            self.assertAlmostEqual(float(r['original_mm'])+float(r['delta_mm']),float(r['empty_hip_mm']),12)
        for key in ('original_mm','empty_hip_mm'):
            difference=min(float(r[key])for r in vals if r['group']=='cross')-max(float(r[key])for r in vals if r['group']=='A')
            self.assertGreater(difference,2.8)
