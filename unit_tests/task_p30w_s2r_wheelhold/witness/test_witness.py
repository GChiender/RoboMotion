from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from s2r_earlystop import fixtures
from s2r_foresight.panel_run import arm
from s2r_wheelhold import witness

class Station(TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)/'panel.jsonl'
    def create(self,third,contact='ok'):
        guard,reader,self.log,self.sensor=witness.connect('K601',arm(contact),third)
        self.reader=reader(True)
        return guard.start(self.p)
    def see(self,g,i):
        image=next(fixtures.frames([dict(expected='normal',variant='clean',seed=9680100+i,n=i)]))
        label=self.reader.vote(image)
        self.assertTrue(g.observe(5000*i,2*i,str(i),label))
    def test_unconfigured(self):
        g=self.create(None)
        self.see(g,1)
        self.assertFalse(g.consume(6400,2,'1'))
        self.assertEqual(g.reason,'contact_shaft_missing')
        self.assertNotIn('consumed',self.p.read_text())
    def test_source_failure(self):
        def broken(t):
            raise RuntimeError()
        g=self.create(broken)
        self.see(g,1)
        self.assertFalse(g.consume(6400,2,'1'))
        self.assertEqual(g.reason,'contact_shaft_unavailable')
        self.assertFalse(g.consume(6400,2,'1'))
        self.assertNotIn('consumed',self.p.read_text())
    def test_drive_loss(self):
        from s2r_wheelhold.witness_plant import device
        g=self.create(device(0))
        self.see(g,1)
        self.assertTrue(g.consume(6400,2,'1'))
        self.see(g,2)
        self.assertFalse(g.consume(11400,4,'2'))
        self.assertEqual(g.reason,'contact_shaft_rate')
        self.assertEqual(self.p.read_text().count('consumed'),1)

    def test_healthy(self):
        from s2r_wheelhold.witness_plant import device
        g=self.create(device())
        for i in (1,2,3):
            self.see(g,i)
            self.assertTrue(g.consume(i*5000+1400,i*2,str(i)))
        self.assertEqual(len(self.sensor),3)
        self.assertFalse(g.consume(16400,6,'3'))
    def test_trip_never_bypassed(self):
        from s2r_wheelhold.witness_plant import device
        g=self.create(device(),'trip')
        self.see(g,1)
        self.assertFalse(g.consume(6400,2,'1'))
        self.assertEqual(g.reason,'contact_trip')
        self.assertEqual(self.sensor,[])
    def test_poll_error(self):
        g=self.create(lambda t:lambda now:1/0)
        self.see(g,1)
        self.assertFalse(g.consume(6400,2,'1'))
        self.assertEqual(g.reason,'contact_shaft_unavailable')
    def test_freeze(self):
        from s2r_wheelhold.witness_plant import device
        g=self.create(device(None,'freeze',location=1))
        self.see(g,1)
        self.assertFalse(g.consume(6400,2,'1'))
        self.assertEqual(g.reason,'contact_shaft_frozen')
        self.assertEqual(self.log[0]['allow'],False)
    def test_late_loss_missed(self):
        from s2r_wheelhold.witness_plant import device
        g=self.create(device(1301,location=1))
        self.see(g,1)
        self.assertTrue(g.consume(6400,2,'1'))
    def test_retag_missed(self):
        from s2r_wheelhold.witness_plant import device
        g=self.create(device(0,'retag',location=1))
        self.see(g,1)
        self.assertTrue(g.consume(6400,2,'1'))

from s2r_wheelhold.witness_plant import device,shaft
from s2r_foresight.panel import Ticket
from dataclasses import replace

class Counter(TestCase):
    def setUp(self):
        self.key=Ticket('K601',2,'action',500)
        self.rows=device()(self.key)(1900)
    def check(self,rows,t=1900):
        return witness.inspect(self.key,t,rows)[0]
    def test_plant(self):
        from math import exp
        self.assertEqual(shaft(200),(600,200))
        w,n=shaft(250,0)
        self.assertAlmostEqual(w,600*exp(-1))
        self.assertAlmostEqual(n,250*(1-exp(-1)))
        self.assertEqual(shaft(201,201),(600,201))
    def test_rate_limit(self):
        a,b,c=self.rows
        for x,expected in ((159,'rate'),(160,None),(240,None),(241,'rate')):
            self.assertEqual(self.check((a,b,replace(c,value=b.value+x))),expected)
            self.assertEqual(self.check((replace(a,value=b.value-x),b,c)),expected)
    def test_freshness(self):
        self.assertIsNone(self.check(self.rows,2000))
        self.assertEqual(self.check(self.rows,2001),'stale')
        a,b,c=self.rows
        self.assertIsNone(self.check((a,b,replace(c,rx=c.at+50))))
        self.assertEqual(self.check((a,b,replace(c,rx=c.at+51))),'time')
        self.assertEqual(self.check((a,b,replace(c,rx=c.at-1))),'time')
        self.assertEqual(self.check(self.rows,c.rx-1),'time')
    def test_invalid_formats(self):
        a,b,c=self.rows
        for bad in [None,float('nan'),False,2**63,-1,1.0]:
            self.assertEqual(self.check((a,b,replace(c,value=bad))),'format')
        self.assertEqual(self.check((a,c)),'count')
        self.assertEqual(self.check((a,c,b)),'stale')
        self.assertEqual(self.check((b,a,c)),'order')
        self.assertEqual(self.check((a,b,replace(c,at=c.at-1))),'order')
    def test_transport(self):
        for bad,reason in [('foreign','source'),('copy','binding'),('delayed','time'),('duplicate','order'),
                           ('absence','count'),('freeze','frozen'),('stale','stale')]:
            self.assertEqual(self.check(device(None,bad)(self.key)(1900)),reason)
