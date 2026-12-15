"""Recheck selected physical diagnostics from stored outputs without integrating."""
from pathlib import Path
import csv,json,unittest
import numpy as np
from s2r_reserve import rr_fit as fit,rr_replay
from s2r_reserve.rr_roll import e,q,p

ROOT=Path(__file__).parent/'正式'

def rows(name):
    with (ROOT/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

class Evidence(unittest.TestCase):
    def test_selection(self):
        info=rr_replay.check(ROOT)
        items=[{k:v if k in ('case','mode')else float(v)for k,v in r.items()}for r in rows('开发误差')]
        self.assertEqual(fit.rank(items)[0],info['best'])
        self.assertEqual(info['lag_ticks'],int(min(info['obs'],key=info['obs'].get)))
        self.assertEqual(len(items),240)
        self.assertEqual({v['case']for v in items},set(q.TRAIN))
    def test_hashes(self):
        index=json.loads((ROOT/'结果.json').read_text())
        self.assertEqual(len(index['files']),29)
        for f,h in index['files'].items():
            self.assertEqual(e.sha(ROOT/f),h)
    def test_recompute_wheel_rmse_and_contact(self):
        for row in rows('各次'):
            k,m=row['case'],row['mode']
            folder=ROOT/('dev' if k in q.TRAIN else 'review')
            with np.load(folder/(k+'.npz'))as z,np.load(folder/(k+'_real.npz'))as r:
                self.assertTrue(np.all(z['prefix_t']<0))
                self.assertEqual(z['at'],r['at'])
                self.assertEqual(z['axes'][-1],'RR_foot_joint')
                v=np.interp(r['state_ns'],p.td,z[m+'_dense'][:,-1])
                self.assertAlmostEqual(np.sqrt(np.mean((v-r['state'][:,-1,1])**2)),float(row['rr']),places=12)
                np.testing.assert_allclose(z[m+'_contact'][:,:,1],z[m+'_loads'][:,:,0],atol=0,rtol=0)
                self.assertEqual(z[m+'_tape'].shape,(400,16,6))
                self.assertEqual(z[m+'_commands'].shape,r['ref'].shape)
    def test_adverse_outcomes_retained(self):
        ax=[r for r in rows('逐轴')if r['band']=='all'and r['mode']=='m57'and r['case']in q.REVIEW]
        self.assertEqual(len(ax),4*19)
        self.assertEqual({(r['case'],r['axis'])for r in ax if r['lost']=='1'},
          {('D2R','RL_foot_joint'),('CL3','FR_foot_joint')})
        self.assertEqual(sum(r['axis']=='RR_foot_joint'and r['passed']=='1'for r in ax),3)
