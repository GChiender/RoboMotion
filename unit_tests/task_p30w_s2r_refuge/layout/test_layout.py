import unittest
from s2r_refuge import layout_bank as bank


class Inventory(unittest.TestCase):
    def test_l1(self):
        maps,lanes,rows,steps,rejections=bank.build()
        self.assertEqual(len(maps),32)
        self.assertEqual(set(maps),{'R'+str(i) for i in range(501,533)})
        self.assertEqual(set(maps),set(lanes))
        self.assertEqual(len({r['grid_cm'] for r in rows}),32)


class Safety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maps,cls.lanes,cls.rows,cls.steps,cls.reject=bank.build()

    def test_l2_hidden_wall(self):
        from s2r_refuge import layout_verify as checker
        s=self.maps['R501']
        blocked=dict(s,boxes=s['boxes']+[[2.5,2.3,2.7,2.9,1.]])
        with self.assertRaisesRegex(ValueError,'lane'):
            checker.inspect(blocked,self.lanes['R501'])

    def test_l3_false_reject(self):
        from s2r_refuge import layout_verify as checker
        fake=dict(self.lanes['R501'],detour=None,status='REVIEW',reason='no route')
        with self.assertRaises(ValueError):
            checker.inspect(self.maps['R501'],fake)

    def test_l3_shortcut(self):
        from s2r_refuge import layout_verify as checker
        lane=self.lanes['R501']
        with self.assertRaises(ValueError):
            checker.inspect(self.maps['R501'],dict(lane,detour=lane['legs']))

    def test_l3_apertures(self):
        from collections import Counter
        from s2r_refuge import layout_verify as checker
        rows=[checker.inspect(m,self.lanes[k]) for k,m in self.maps.items()]
        self.assertEqual(Counter(r['passage'] for r in rows),{'north':8,'south':8,'closed':16})
        self.assertEqual(sum(r['stage']=='detour' for r in self.reject),16)
        self.assertTrue(all(r['estimated_s']<30 and r['clearance_m']>=.8-1e-8 for r in self.steps))

    def test_l4_intents(self):
        from patrol30.mission import plan
        for site,m in self.maps.items():
            counts,tasks=plan(m)
            self.assertEqual(counts,list(map(len,self.lanes[site]['legs'])))
            self.assertTrue(all(bank.math.dist(a,b) < 1e-8 for a,b in zip([p for i,p,h,scan in tasks if scan],m['points'],strict=True)))
            self.assertLess(bank.math.dist(tasks[-1][1],m['start']),1e-8)
            self.assertLessEqual(len(tasks),48)
