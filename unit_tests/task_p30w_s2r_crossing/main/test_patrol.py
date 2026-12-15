import unittest
import numpy as np
from s2r_crossing import agent,experiment as ex,metrics,grade

class Patrol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=ex.scenario()
        cls.jobs=ex.schedule(cls.cfg,'full')

    def test_map_inventory(self):
        sites={j[2] for j in self.jobs}
        self.assertEqual(len(self.jobs),232)
        self.assertEqual(len(sites),32)
        self.assertEqual(len({self.cfg['standard']['cfg']['maps'][s]['hash'] for s in sites}),32)
        self.assertEqual(len({self.cfg['standard']['cfg']['maps'][s]['family'] for s in sites}),8)
        for site in sites:
            for side in ['left','right','clear']:
                self.assertIn(agent.select(self.cfg,site,side),self.jobs)
    def test_scope(self):
        for name in ['../U801','U833','U800','u801']:
            with self.assertRaises(ValueError):agent.select(self.cfg,name,'clear')
        with self.assertRaises(ValueError):agent.select(self.cfg,'U801','clear','medium','4451')
        with self.assertRaises(ValueError):agent.select(self.cfg,'U801','clear','live')
    def test_phase(self):
        for d in self.cfg.values():
            for site,kind,_ in d['tasks']:
                if kind not in ('avoid_left','avoid_right','avoid_clear'):continue
                c=d['cfg']['conditions'][kind][site]
                self.assertEqual(c['at']+c['start'],c['reference'])
                self.assertEqual(c['line_offset'],0.)
    def test_world_approach(self):
        c=dict(kind='sudden',target=True,side=1,anchor=[0.,0.,0.],distance=1.4,at=1400,start=2600)
        poses=np.zeros((17001,7));poses[:,3]=1
        entry,old,inside,gap=metrics.world(c,poses,1648)
        self.assertEqual(old,4000)
        self.assertTrue(3799<=entry<=3801)
        self.assertGreater(gap,750)
        self.assertFalse(inside[12000])
    def test_absent_camera(self):
        with self.assertRaises(Exception):grade.compare([])
        c=self.cfg['standard']['cfg']['conditions']['avoid_clear']['U801']
        self.assertIsNone(next(ex.packets('U801',c,'absent'),None))
    def test_alarms_cannot_authorize(self):
        rows=[]
        for s in ex.split.world.SITES:
            for k in ['avoid_clear','avoid_left','avoid_right']:
                rows.append(dict(site=s,kind=k,batch='standard',name='medium',passed=1,
                                 complete=1,panels=3,gap_mm=800))
        self.assertEqual({r['status'] for r in grade.compare(rows)},{'REVIEW'})
