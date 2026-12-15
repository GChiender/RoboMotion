from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from patrol30.dispatch import Dispatch
from s2r_response import renew

class Review(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/'base.db'
        self.job='renew-test'
        self.counts=[1,1,1,1]
        agent=Dispatch(self.job,':memory:',self.counts)
        try:
            for ms in (0,200,400,600,800):
                self.last=agent.tick(ms,True,connected=ms!=800,done=ms==400,error_m=0.,error_deg=0.,clearance_confirmed=True)
            self.assertEqual((self.last['index'],self.last['status']),(1,'REVIEW'))
            self.proof=renew.save(agent,self.path)
        finally:
            agent.close()

    def open(self,now=1000):
        a=renew.restore(self.job,self.counts,self.path,self.proof,now)
        self.addCleanup(a.close)
        return a

    def test_duplicate_without_resend(self):
        agent=self.open()
        r=agent.tick(800,True,connected=False,clearance_confirmed=True)
        self.assertEqual((r['status'],r['index'],r['action_id'],r['effects'],r['permit']),
                         ('DUPLICATE',1,'renew-test:P30W:1:0:1',[],False))
        self.assertEqual(r['action'],self.last['action'])
        r=agent.tick(1000,True,connected=True,clearance_confirmed=True)
        self.assertEqual((r['status'],r['index'],r['action_id'],r['effects'],r['permit']),
                         ('REVIEW',1,'renew-test:P30W:1:0:1',['STOP','ALERT'],False))

    def test_missing_or_incorrect_proof(self):
        from dataclasses import replace
        for proof in (None,replace(self.proof,cursor=0),replace(self.proof,pending='wrong'),
                      replace(self.proof,digest=''),replace(self.proof,last_ms=600)):
            with self.subTest(proof=proof),self.assertRaises(ValueError):
                self.addCleanup(renew.restore(self.job,self.counts,self.path,proof,1000).close)

    def test_wrong_job_or_route(self):
        for job,counts in [('wrong',self.counts),(self.job,[2,1,1,1])]:
            with self.subTest(job=job),self.assertRaises(ValueError):
                self.addCleanup(renew.restore(job,counts,self.path,self.proof,1000).close)

    def test_checkpoint_freshness(self):
        self.open(1050)
        for now in (799,1051):
            with self.subTest(now=now),self.assertRaises(ValueError):
                self.open(now)

    def test_refuse_feedback(self):
        with self.assertRaises(ValueError):
            self.open().tick(1000,True,done=True,error_m=0.,error_deg=0.)

    def test_conflict(self):
        with self.assertRaises(ValueError):
            self.open().tick(800,True,connected=True,clearance_confirmed=True)

    def test_repeated_guarded_ticks(self):
        a=self.open()
        for ms in [1000,1200,1200,1400]:
            r=a.tick(ms,True,connected=ms>1000,clearance_confirmed=True)
            self.assertEqual((r['index'],r['action_id'],r['permit'],r['complete']),(1,self.last['action_id'],False,False))
        for ms in (600,1651):
            with self.subTest(ms=ms),self.assertRaises(ValueError):
                self.open().tick(ms,True)

    def test_state_conflict_with_matching_bytes(self):
        from dataclasses import replace
        from hashlib import sha256
        import json,sqlite3
        from contextlib import closing
        for attr,value in [('cursor',0),('active','missing'),('queue',[]),('started_ms',400),
                           ('terminal','COMPLETED'),('fault',None),('epoch',1),('cancel',True)]:
            p=self.path.with_name(attr+'.db')
            p.write_bytes(self.path.read_bytes())
            with closing(sqlite3.connect(p)) as cx,cx:
                state=json.loads(cx.execute('select state from sessions').fetchone()[0])
                state[attr]=value
                cx.execute('update sessions set state=?',(json.dumps(state),))
            proof=replace(self.proof,digest=sha256(p.read_bytes()).hexdigest())
            with self.subTest(attr=attr),self.assertRaises(ValueError):
                self.addCleanup(renew.restore(self.job,self.counts,p,proof,1000).close)

    def test_accepted_and_review_events(self):
        from dataclasses import replace
        from hashlib import sha256
        import sqlite3
        from contextlib import closing
        for i,sql in enumerate(("DELETE FROM events WHERE event='t600'",
                                "UPDATE events SET answer='{}' WHERE event='t800'",
                                "UPDATE sessions SET open=0")):
            p=self.path.with_name(f'bad-{i}.db')
            p.write_bytes(self.path.read_bytes())
            with closing(sqlite3.connect(p)) as cx,cx:
                cx.execute(sql)
            proof=replace(self.proof,digest=sha256(p.read_bytes()).hexdigest())
            with self.subTest(sql=sql),self.assertRaises(ValueError):
                self.addCleanup(renew.restore(self.job,self.counts,p,proof,1000).close)

    def test_corrupt_bytes(self):
        self.path.write_bytes(b'not a database')
        with self.assertRaises(ValueError):
            self.open()

    def test_original_image_not_written(self):
        before=self.path.read_bytes()
        first=self.open()
        second=self.open()
        self.assertEqual(first.tick(1000,True),second.tick(1000,True))
        self.assertEqual(self.path.read_bytes(),before)
