import unittest
from s2r_pairpath import outage as o
class Registration(unittest.TestCase):
    def test_reject(self):
        with self.assertRaises(ValueError):o.entry('bypass','V701')
        with self.assertRaises(ValueError):o.entry('edge10','K632')
    def test_run(self):
        self.assertEqual(o.entry('edge10','V701'),'edge10')

class Clock(unittest.TestCase):
    def test_clip(self):
        from s2r_pairpath.outage_clock import table
        raw={r['seq']:r for r in table('burst')}
        self.assertIn(405,raw)
        self.assertEqual(raw[405]['da']-raw[405]['f'],1585204195)
        self.assertEqual(raw[405]['db']-raw[405]['r'],1632718529)
        self.assertEqual([i for i,r in raw.items() if r['missing']=='both'],list(range(413,421)))
        self.assertEqual(raw[421]['missing'],'rear')
    def test_single(self):
        from s2r_pairpath.outage_clock import table
        r=[v for v in table('front') if v['missing']]
        self.assertEqual([(m['seq'],m['missing'],m['f']) for m in r],[(209,'front',None)])
    def test_safety(self):
        from s2r_pairpath.outage_clock import table
        pairs=[m for m in table('burst') if m['seq']==423]
        self.assertEqual(len(pairs),1)
        row=pairs[0]
        self.assertGreater(row['f'],row['r'])
        self.assertEqual(row['stamp'],row['r'])
        self.assertEqual(row['end'],max(row['da'],row['db'])+10000000)

class Frozen(unittest.TestCase):
    def test_lighting_hook(self):
        from s2r_lighting import scene
        from s2r_pairpath.outage_freeze import frozen
        original=scene.Room
        with frozen():
            self.assertIsNot(scene.Room,original)
        self.assertIs(scene.Room,original)
class VetoClock(unittest.TestCase):
    def test_strict_age(self):
        from s2r_pairpath.outage_metrics import expiry_ms
        self.assertEqual(expiry_ms(10_000_000,0),260)
        self.assertEqual(expiry_ms(10_000_000,1),240)
        self.assertEqual(expiry_ms(0,0),240)
    def test_motion_history(self):
        from s2r_pairpath.outage_metrics import rest
        self.assertEqual(rest([1,0,0,1,0],5),80)
        self.assertEqual(rest([1,0,0,1,0],3),20)
        self.assertEqual(rest([0,0],2),0)
        self.assertIsNone(rest([1,1],2))
