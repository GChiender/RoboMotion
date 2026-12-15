import unittest,csv
from pathlib import Path
from s2r_unseen import rooms
from s2r_jointpatrol.layouts import geom
class NewRooms(unittest.TestCase):
    def test_geometry_differs_from_historical_sample(self):
        m,c,row=rooms.layout(0)
        with (Path(__file__).resolve().parents[2]/'task_p30w_s2r_jointpatrol/main/环境索引.csv').open(encoding='utf-8-sig') as f:
            old=list(csv.DictReader(f))
        self.assertEqual(len(old),396)
        matches=[r['地图'] for r in old if r['厘米栅格SHA256']==row['grid_cm'] or r['归一形状SHA256']==row['shape_sha256']]
        self.assertEqual(matches,[])
        self.assertEqual(row['site'],'Z401')
        self.assertEqual(c['legs'][-1][-2],[1.2,5.6])
        self.assertTrue(geom.planner.allowed(m,c['reservation'],c['legs']))

class Bank(unittest.TestCase):
    def setUp(self):
        self.bank=rooms.load(rooms.HERE/'地图冻结.json')
    def test_rejected(self):
        self.bank['closures']['Z423']['legs'][1][0]=[0,0]
        with self.assertRaisesRegex(ValueError,'unreachable'): rooms.validate(self.bank)
    def test_substituted(self):
        self.bank['maps']['Z401']['boxes'][1][4]=.01
        with self.assertRaisesRegex(ValueError,'map drift'): rooms.validate(self.bank)
    def test_fake_renaming(self):
        self.bank['table'][0]['grid_cm']=self.bank['table'][15]['grid_cm']
        with self.assertRaisesRegex(ValueError,'duplicates'): rooms.validate(self.bank)
    def test_rollout_uses_new_bank(self):
        from s2r_unseen import run
        spec=run.plan('单穿')
        key=spec['jobs'][0][0];cfg=spec['cases'][key]['cfg']
        self.assertEqual(sorted(cfg['maps']),sorted(self.bank['maps']))
        self.assertEqual(len(spec['jobs']),32)
        self.assertFalse(spec['device'])
        self.assertEqual(spec['standstill']['profile'],'combined')
        for j,r in zip(spec['jobs'],self.bank['table']):
            self.assertEqual(j[1],r['site'])
            self.assertEqual(cfg['conditions'][j[2]][j[1]]['reference'],r['late'])
