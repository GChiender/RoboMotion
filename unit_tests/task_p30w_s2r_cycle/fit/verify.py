"""Independent saved-array checks, raw-axis reconstruction and variant reruns."""
from pathlib import Path
import unittest, sys,json,hashlib,csv
import numpy as np
from s2r_cycle import reclock,run_cycle,forward,mixed
from s2r.identify import group
from s2r import yaw
from tempfile import TemporaryDirectory
root=(Path.home() / 'Workspace/RoboDog/实验')
tag='手动双向三圈_20261212T100859Z'
src=root/'P30W_动作整理'/tag/'主操作段_原频率.npz'
o=root/'P30W_仿真训练'/tag
here=o/'原厂策略闭环/周期复核'
old=root/'P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入'
def read(p):return json.loads(p.read_text())
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Products(unittest.TestCase):
    def test_no_leakage_and_rescore(self):
        raw=dict(np.load(src))
        for label in ('闭环辨识','整形与步频'):
            files=here/label
            frozen=read(files/'frozen.json')
            check=read(files/'check.json')
            self.assertEqual(check['frozen_sha256'],hashfile(files/'frozen.json'))
            self.assertEqual(len(frozen['first']),99 if label=='闭环辨识' else 162)
            self.assertEqual(frozen['selected'],min((r for r in frozen['first'] if r['stable']),key=lambda r:r['comparison']))
            for split in ('first','second'):
                self.assertEqual(frozen['selected']['params'],check[split][-1]['params'])
                ref=group(raw, int(split=='second'))
                for r in check[split]:
                    name=split+'_'+'_'.join(map(str,r['params']))+'.npz'
                    z=dict(np.load(files/name))
                    np.testing.assert_array_equal(z['board'],ref['board'])
                    if 'tick_ns' in z:
                        np.testing.assert_array_equal(np.diff(z['tick_ns']),10_000_000)
                    t=z['board']; sim=z['sim']
                    j=np.searchsorted(raw['state_board_ns'],t,side='right')-1
                    v=raw['state'][j]
                    ax=[]
                    for i,n in enumerate(raw['joint_names']):
                        wheel=n.endswith('_foot_joint')
                        estimate=sim[:,(26 if wheel else 10)+list(z['axis_names']).index(n)]
                        ax.append(np.mean((estimate-v[:,i,int(wheel)])**2)**.5)
                    np.testing.assert_allclose(ax,r['per_axis_rmse_rad_or_rad_s'],rtol=1e-12)
                    q=sim[:,3:7]
                    g=np.unwrap(np.arctan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2)))
                    self.assertAlmostEqual(np.mean(np.degrees(g-g[0]-ref['angle'])**2)**.5,r['yaw_rmse_deg'],places=8)
    def test_standalone_replay(self):
        for label in ('闭环辨识','整形与步频'):
            files=here/label
            r=read(files/'check.json')['second'][-1]
            params=tuple(r['params'])
            if label=='闭环辨识': self.assertEqual(run_cycle.evaluate((src,o,1,params,None)),dict(r,params=params))
            else: self.assertEqual(reclock.evaluate((src,1,params,None)),dict(r,params=params))
    def test_refit_unchanged(self):
        with TemporaryDirectory() as temp:
            for label in ['指令条件预测','双速度预测']:
                target=Path(temp)/label
                if label=='双速度预测':mixed.run(src,old,target)
                else:forward.run(src,target)
                for f in target.iterdir():
                    self.assertEqual(hashfile(f),hashfile(here/label/f.name))
    def test_common_eval(self):
        for key in ['次组','原地左转60度_003','原地右转60度_002']:
            b=np.load(here/'双速度预测'/(key+'.npz'))
            a=np.load(here/('指令条件预测/second.npz' if key=='次组' else '旧场诊断/'+key+'.npz'))
            n=len(b['board_ns'])
            for item in ['board_ns','measured']:np.testing.assert_array_equal(b[item],a[item][:n])
            info=read(here/'双速度预测/scores.json')['results'][key]
            for name in ('linear','interaction'):
                err=np.mean((b[name]-b['measured'])**2,axis=0)**.5
                np.testing.assert_allclose(err,info[name]['rmse'])
if __name__=='__main__':unittest.main(verbosity=2)
