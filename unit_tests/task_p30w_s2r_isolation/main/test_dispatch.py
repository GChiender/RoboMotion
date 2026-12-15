import unittest
from s2r_isolation.queue import decide,blockers
from s2r_isolation.clock import actual

class Rules(unittest.TestCase):
    def test_slots(self):
        self.assertEqual(actual([{'seq':7},{'seq':835},{'seq':5308}]),[4473,0,4473])
    def test_one_stale(self):
        r=decide(dict(order=['A','B'],deferred=['C'],state='PROPOSED'),['expired'])
        self.assertEqual((r['state'],r['order'],r['deferred']),('REVIEW',[],['A','B','C']))
    def test_clear(self):
        r=decide(dict(order=['B'],deferred=[],state='PROPOSED'),[])
        self.assertEqual((r['state'],r['order']),('PROPOSED',['B']))
    def test_missing_evidence(self):
        with self.assertRaises(ValueError):blockers([],[],['V702'])
    def test_unconfirmed(self):
        self.assertEqual(blockers([dict(late=0,changes=0,pairs=8074,crops=0)],
          [dict(site='V702',qualified='0',complete='1')],['V702']),['V702'])
    def test_unrequested(self):
        self.assertEqual(blockers([dict(late=0,changes=0,pairs=8074,crops=0)],
          [dict(site='V702',qualified='0',complete='1')],['V703']),['V703'])
    def test_clock(self):
        self.assertEqual(blockers([dict(late=1,changes=0,pairs=8074,crops=0)],[],[]),['expired'])
    def test_difference(self):
        self.assertEqual(blockers([dict(late=0,changes=2,pairs=8074,crops=0)],[],[]),['difference'])
