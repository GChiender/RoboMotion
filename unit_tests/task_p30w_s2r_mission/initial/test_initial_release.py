import unittest
import os
from pathlib import Path
import numpy as np
from s2r_mission.initial_run import c, NAMES, LABELS, FORECAST, hypothesis


@unittest.skipUnless(os.environ.get('P30_INITIAL'), 'explicit artifact directory')
class Release(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ['P30_INITIAL'])

    def test_decisions(self):
        for phase, filename, names in (('开发','冻结.json',c.TRAIN), ('复验','复验.json',c.TEST)):
            data = c.read(self.root/phase/'指标.csv')
            rows = []
            for n in names:
                selected = [row for row in data if row['source']==n]
                self.assertEqual([row['model'] for row in selected], [k for k in NAMES+FORECAST for _ in range(3)])
                rows.append(np.array([[float(row[k])for k in LABELS] for row in selected]).reshape(10,3,5))
            result = hypothesis.decision(np.stack(rows))
            self.assertEqual(result,c.load(self.root/filename)['scores'])

    def test_all_histories(self):
        n=0
        for phase in ('开发','复验'):
            folder = self.root/phase
            for row in c.read(folder/'轨迹.csv'):
                with np.load(folder/row['file']) as data, np.load(folder/(row['segment']+'_initial.npz'))as obs:
                    n += len(data['start'])
                    query = data['start'][:,None]-20*c.MS*np.arange(5)
                    for k,limit in [('imu_ns',10),('state_ns',4)]:
                        age = query-obs[k]
                        self.assertTrue((age>0).all() and (age<=limit*c.MS).all())
                    for i in range(len(query)):
                        states,weights = hypothesis.points(obs['values'][i],obs['gaps'][i])
                        np.testing.assert_array_equal(states,obs['points'][i])
                        np.testing.assert_array_equal(weights,obs['weights'][i])
        self.assertEqual(n,330)

    def test_crossed_commands(self):
        with np.load(self.root/'CR2干预.npz') as data:
            self.assertEqual(data['held'].shape,(3,400,16,6))
            self.assertEqual(data['sim'].shape,(3,3,11,42))
            idx = list(data['labels']).index('history')
            with np.load(self.root/'复验/CR2.npz') as z:
                np.testing.assert_array_equal(data['sim'][idx,idx],z['sim'][23,NAMES.index('history')])
