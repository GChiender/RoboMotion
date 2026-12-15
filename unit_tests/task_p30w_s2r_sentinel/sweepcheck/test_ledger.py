import unittest, json, gzip
from pathlib import Path
from s2r_sentinel import ledger

ROOT=Path(__file__).resolve().parents[1]/'main/整批'
SCENE=json.loads((ROOT/'设计.json').read_text())['maps']['F01']


def load(case='nominal'):
    with gzip.open(ROOT/f'F01/F01-{case}.json.gz') as file:
        return json.load(file)


class Check(unittest.TestCase):
    def test_l1_normal(self):
        for case in ('nominal','link'):
            self.assertTrue(ledger.verify(SCENE,case,ROOT,load(case)).get('verified'))

    def test_l2_receipt(self):
        d=load()
        d['receipts'][0][-1]='foreign'
        with self.assertRaises(ValueError):
            ledger.verify(SCENE,'nominal',ROOT,d)

    def test_l2_photo(self):
        d=load()
        d['result']['observations'][0]['file']='other.png'
        with self.assertRaises(ValueError):
            ledger.verify(SCENE,'nominal',ROOT,d)

    def test_l2_intent(self):
        d=load()
        d['tasks'][0][1][0]+=.2
        with self.assertRaises(ValueError):
            ledger.verify(SCENE,'nominal',ROOT,d)

    def test_l3_resume(self):
        d=load('link')
        d['trace'][-1][6]=.1
        with self.assertRaises(ValueError):
            ledger.verify(SCENE,'link',ROOT,d)

    def test_l3_stop(self):
        d=load('link')
        d['result']['stop_ms']-=20
        with self.assertRaises(ValueError):
            ledger.verify(SCENE,'link',ROOT,d)

    def test_l4_database(self):
        events=load()['events']
        events[0]['reason']='altered'
        _,steps=ledger.intent(SCENE)
        with self.assertRaisesRegex(ValueError,'event differs'):
            ledger.db_check(ROOT/'F01/F01-nominal.db','F01-nominal:P30W:1',steps,events)

    def test_l4_family_selection(self):
        jobs=list(ledger.inputs(ROOT))
        self.assertEqual(len({s['family'] for s,c in jobs}),99)
        self.assertEqual([c for s,c in jobs],['nominal','link']*99)
