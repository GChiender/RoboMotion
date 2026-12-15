from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from s2r_earlystop import fixtures
from s2r_foresight.panel_run import arm
from s2r_station.gate import connect

class Station(TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)/'panel.jsonl'
    def create(self,signal):
        self.images=iter(fixtures.frames([dict(expected='normal',variant='clean',seed=9680100+i,n=i) for i in range(1,4)]))
        guard,reader,self.log=connect('K601',signal)
        self.reader=reader(True)
        return guard.start(self.p)
    def see(self,g,i):
        label=self.reader.vote(next(self.images))
        self.assertTrue(g.observe(5000*i,2*i,str(i),label))
    def test_good(self):
        g=self.create(arm('ok'))
        for i in range(1,4):
            self.see(g,i)
            self.assertTrue(g.consume(5000*i+1400,2*i,str(i)))
        self.assertEqual([r['allow'] for r in self.log],[True]*3)
        self.assertFalse(g.consume(16500,6,'3'))
    def test_absent(self):
        g=self.create(None);self.see(g,1)
        self.assertFalse(g.consume(6400,2,'1'))
        self.assertEqual(g.reason,'contact_missing')
        self.assertFalse(g.observe(9000,4,'2','normal'))
        self.assertNotIn('consumed',self.p.read_text())
    def test_trip(self):
        g=self.create(lambda t:arm('trip' if t.station==2 else 'ok')(t))
        self.see(g,1);self.assertTrue(g.consume(6400,2,'1'));self.see(g,2)
        self.assertFalse(g.consume(11400,4,'2'))
        self.assertEqual(g.reason,'contact_trip')
        self.assertEqual(self.p.read_text().count('consumed'),1)
        self.assertFalse(g.consume(11600,4,'2'))
    def test_rebound(self):
        g=self.create(arm('ok'));self.see(g,1)
        self.assertFalse(g.consume(6400,2,'other'))
    def test_rejected_photo(self):
        g=self.create(arm('ok'))
        self.assertFalse(g.observe(5000,2,'1','normal'))
        self.assertFalse(g.consume(6400,2,'1'))
