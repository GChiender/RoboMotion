from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from s2r_response import renew
from s2r_stride import resume


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'root.db'
        self.job='resume-test'
        self.counts=[1,1,1,1]
        d=renew.Dispatch(self.job,':memory:',self.counts)
        try:
            for ms in range(0,1000,200):
                r=d.tick(ms,True,connected=ms!=800,done=ms==400,error_m=0.,error_deg=0.,clearance_confirmed=True)
            self.assertEqual((r['status'],r['index']),('REVIEW',1))
            self.first=renew.save(d,self.path)
        finally:
            d.close()

    def test_identity_after_second_save(self):
        r=renew.restore(self.job,self.counts,self.path,self.first,1000)
        self.addCleanup(r.close)
        r.tick(1000,True,connected=True)
        p=self.path.with_name('second.db')
        proof=resume.reseal(r,p)
        self.assertEqual(proof.pending,self.first.pending)
        r2=renew.restore(self.job,self.counts,p,proof,1200)
        self.addCleanup(r2.close)
        self.assertEqual(r2.tick(1200,True)['action_id'],self.first.pending)

    def open(self):
        r=renew.restore(self.job,self.counts,self.path,self.first,1000)
        self.addCleanup(r.close)
        return r

    def test_replayed_frame_cannot_refresh_proof(self):
        r=self.open()
        r.tick(800,True,connected=False,clearance_confirmed=True)
        dest=self.path.with_name('repeat.db')
        with self.assertRaisesRegex(ValueError,'new observation'):
            resume.reseal(r,dest)
        self.assertFalse(dest.exists())

    def test_prefix_edit_in_memory(self):
        r=self.open()
        r.tick(1000,True)
        db=r._dispatch._graph.db
        with db:
            db.execute("UPDATE events SET digest=? WHERE event='t200'",('0'*64,))
        dest=self.path.with_name('next.db')
        with self.assertRaisesRegex(ValueError,'prefix'):
            resume.advance(r,self.path,dest)
        self.assertFalse(dest.exists())

    def test_multigeneration_reconnect(self):
        from contextlib import closing
        import hashlib
        source=self.path
        proof=self.first
        checks=[(source,proof)]
        connected=False
        for generation in range(6):
            now=proof.last_ms+200
            with closing(renew.restore(self.job,self.counts,source,proof,now)) as r:
                kw=dict(connected=connected,clearance_confirmed=True)
                d=r.tick(now-200,True,**kw)
                with self.assertRaisesRegex(ValueError,'conflicting duplicate'):
                    r.tick(now-200,True,**dict(kw,connected=not connected))
                with self.assertRaisesRegex(ValueError,'observation only'):
                    r.tick(now,True,done=True,error_m=0.,error_deg=0.)
                self.assertEqual(r.tick(now-200,True,**kw),d)
                self.assertEqual((d['action_id'],d['effects'],d['status']),(self.first.pending,[],'DUPLICATE'))
                connected=not connected
                z=r.tick(now,True,connected=connected,clearance_confirmed=True)
                self.assertEqual((z['action_id'],z['permit'],z['complete'],z['status'],z['effects']),
                                 (self.first.pending,False,False,'REVIEW',['STOP','ALERT']))
                dst=self.path.with_name(str(generation)+'.db')
                proof=resume.advance(r,source,dst)
                self.assertEqual((proof.cursor,proof.last_ms,proof.pending),(1,now,self.first.pending))
                source=dst
                checks.append((source,proof))
        self.assertEqual(len(set(p.digest for _,p in checks)),7)
        for source,p in checks:
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),p.digest)

    def test_refuse_previous_with_current_proof(self):
        r=self.open()
        r.tick(1000,True)
        second=self.path.with_name('second.db')
        proof=resume.advance(r,self.path,second)
        with self.assertRaisesRegex(ValueError,'digest'):
            self.addCleanup(renew.restore(self.job,self.counts,self.path,proof,1200).close)

    def test_stale_previous_generation(self):
        with self.assertRaisesRegex(ValueError,'stale'):
            self.addCleanup(renew.restore(self.job,self.counts,self.path,self.first,1200).close)

    def test_do_not_replace(self):
        r=self.open()
        r.tick(1000,True)
        raw=self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            resume.advance(r,self.path,self.path)
        self.assertEqual(raw,self.path.read_bytes())

    def test_parent_must_match(self):
        r=self.open()
        r.tick(1000,True)
        other=self.path.with_name('other.db')
        next_path=self.path.with_name('later.db')
        other.write_bytes(b'unrelated data')
        with self.assertRaisesRegex(ValueError,'previous digest'):
            resume.advance(r,other,next_path)
        self.assertFalse(next_path.exists())

    def test_cursor_and_id_defense(self):
        for name,val in [('_index',0),('_active',self.first.pending)]:
            r=self.open()
            r.tick(1000,True)
            setattr(r._dispatch,name,val)
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'identity'):
                resume.advance(r,self.path,self.path.with_name('next.db'))

    def test_reject_guard_reset(self):
        import json
        r=self.open()
        r.tick(1000,True)
        db=r._dispatch._graph.db
        with db:
            s=json.loads(db.execute('SELECT state FROM sessions').fetchone()[0])
            s['fault']=None
            db.execute('UPDATE sessions SET state=?',(json.dumps(s),))
        with self.assertRaisesRegex(ValueError,'fault'):
            resume.advance(r,self.path,self.path.with_name('next.db'))

    def test_stale_tick_after_restart(self):
        r=self.open()
        with self.assertRaisesRegex(ValueError,'clock'):
            r.tick(1051,True)
        with self.assertRaisesRegex(ValueError,'clock'):
            r.tick(600,True)
        self.assertEqual(r.tick(1050,True)['status'],'REVIEW')
