"""Consumer-side acceptance checks independent from the score reducer."""
import unittest,csv,json
from pathlib import Path
import numpy as np
from s2r_impact import axle_rank as rank
from s2r_impact.axle_roll import q,e
D=Path(__file__).resolve().parent/'正式'

def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

class Results(unittest.TestCase):
    def test_hashes(self):
        report=json.loads((D/'核验.json').read_text())
        for k,v in report['files'].items():self.assertEqual(e.sha(D/k),v)
        self.assertEqual(rank.verify(D),['base','m57','a54','a78'])
        self.assertEqual(report['rollouts'],392)
    def test_offline_identity(self):
        whole={(r['case'],r['mode']):r for r in rows('各次')}
        for k in q.REVIEW:
            with np.load(D/f'review/{k}.npz')as pred,np.load(D/f'review/{k}_measured.npz')as obs:
                d=pred['a54_dense']
                v=np.array([np.interp(obs['state_ns'],np.arange(401)*500000,d[:,i]) for i in range(38,42)]).T
                err=v-obs['state'][:,-4:,1]
                for tag,series in [('wheel',err),('RL',err[:,2]),('RR',err[:,3])]:
                    self.assertAlmostEqual(np.sqrt(np.mean(series**2)),float(whole[k,'a54'][tag]),places=10)
                self.assertLess(float(whole[k,'a54']['wheel']),float(whole[k,'m57']['wheel']))
    def test_two_inputs_differ(self):
        for k in q.REVIEW:
            with np.load(D/f'review/{k}.npz')as pred,np.load(D/f'review/{k}_given.npz')as replay:
                np.testing.assert_array_equal(pred['a54_dense'][0],replay['a54_given_dense'][0])
                self.assertGreater(abs(pred['a54_tape']-replay['a54_given_tape']).max(),1.e-3)
    def test_unresolved(self):
        sel=[r for r in rows('力矩边沿')if float(r['scale'])==1 and r['case'] in q.REVIEW]
        self.assertEqual(len(sel),64)
        self.assertEqual(sum(r['status']=='unknown'for r in sel),18)
        self.assertTrue(all(r['right_ms']=='' for r in sel if r['status']=='unknown'))
    def test_signed_additivity(self):
        vals=rows('轮缘分解')
        self.assertEqual(len(vals),1536)
        for i in range(0,len(vals),12):
            for j in range(i,i+3):
                row=vals[j:j+12:3]
                self.assertEqual([r['term']for r in row],['total','body','leg','wheel'])
                for stat in ('real_mps','sim_mps','diff_mps'):
                    self.assertAlmostEqual(float(row[0][stat]),sum(float(r[stat])for r in row[1:]),places=10)
