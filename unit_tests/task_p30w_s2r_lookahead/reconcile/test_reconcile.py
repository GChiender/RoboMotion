from pathlib import Path
import json
import tempfile
import unittest
from s2r_lookahead import link_reconcile as r


class Adapter(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        folder=Path(self.tmp.name)
        self.data,self.db=r.restore(r.SOURCE,'U801-pivot',folder)
        self.key='U801-pivot:P30W:1'
        self.last=self.data['events'][-1]
        self.t=self.last['ms']

    def test_checkpoint(self):
        earlier=self.data['checkpoint']
        d=self.data['duplicate']
        result=r.adapt(self.db,self.key,d,self.t-3000,earlier)
        self.assertFalse(result['permit'])
        self.assertEqual(result['effects'],[])
        self.assertEqual(result['cursor'],15)
        self.assertEqual(result['pending'],'U801-pivot:P30W:1:0:15')
        self.assertEqual(result['status'],'REVIEW')

    def test_stale(self):
        self.assertTrue(r.adapt(self.db,self.key,self.last,self.t+250)['resolved'])
        self.assertEqual('stale',r.adapt(self.db,self.key,self.last,self.t+251)['error'])
        self.assertFalse(r.adapt(self.db,self.key,self.last,self.t-1)['resolved'])

    def test_denial(self):
        p=self.db.parent/'bad.db'
        p.write_bytes(b'bad database')
        probes=[(p,self.key,self.last),(p.with_name('missing.db'),self.key,self.last),
                (self.db,self.key+'x',self.last),(self.db,self.key,dict(self.last,permit=True))]
        for db,key,e in probes:
            res=r.adapt(db,key,e,self.t)
            self.assertTrue(res['status']=='REVIEW' and not res['permit'] and not res['resolved'])
            self.assertIsNone(res['pending'])
            self.assertIsNone(res['cursor'])
        self.assertFalse(p.with_name('missing.db').exists())

    def test_wrong_checkpoint(self):
        bad=dict(self.data['checkpoint'],active='foreign')
        self.assertFalse(r.adapt(self.db,self.key,self.data['duplicate'],self.t-3000,bad)['resolved'])

    def test_stale_checkpoint_before_restart(self):
        e=self.data['events'][(self.t-3000)//200]
        bad=dict(self.data['checkpoint'])
        bad['guard']=dict(bad['guard'],last_ms=e['ms']-251)
        r0=r.adapt(self.db,self.key,e,e['ms'],bad)
        self.assertEqual(r0['error'],'stale')
        self.assertFalse(r0['resolved'])

    def test_duplicate_requires_real_receipt(self):
        duplicate=dict(self.data['duplicate'],action_id='other-job')
        result=r.adapt(self.db,self.key,duplicate,self.t-3000,self.data['checkpoint'])
        self.assertFalse(result['resolved'])

    def test_event_denied_on_false_latch(self):
        bad=dict(self.data['checkpoint'],fault=None)
        self.assertFalse(r.adapt(self.db,self.key,self.data['duplicate'],self.t-3000,bad)['resolved'])
