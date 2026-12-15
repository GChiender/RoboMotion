import unittest
import tempfile
from pathlib import Path
from patrol30.dispatch import Dispatch

class TestDispatch(unittest.TestCase):
    def task(self, job='A', db=':memory:', counts=None):
        d=Dispatch(job,db,counts)
        self.addCleanup(d.close)
        return d

    def test_d1_queue_then_measure(self):
        d=self.task()
        first=d.tick(0,True)
        self.assertEqual(first['status'],'QUEUED')
        self.assertFalse(first['permit'])
        next_=d.tick(200,True)
        self.assertEqual(next_['status'],'ACCEPTED')
        self.assertTrue(next_['permit'])
        self.assertIn('EXECUTE',next_['effects'])
        for i in range(2,13):
            r=d.tick(i*200,i%3==0)
            self.assertEqual((r['status'],r['index'],r['permit'],r['action_id']),
                             ('RUNNING',0,True,next_['action_id']))

    def test_d2_waypoints(self):
        d=self.task(counts=[2,1,2,2])
        d.tick(0,True)
        expected=['navigate','navigate','inspect','navigate','inspect',
                  'navigate','navigate','inspect','navigate','return_home']
        ids=set()
        for index,skill in enumerate(expected):
            start=200+index*400
            a=d.tick(start,True)
            self.assertEqual((a['permit'],a['index'],a['action']['skill']),(True,index,skill))
            self.assertNotIn(a['action_id'],ids)
            ids.add(a['action_id'])
            done=d.tick(start+200,True,done=True,error_m=.08,error_deg=5.)
            self.assertEqual(done['status'],'COMPLETED' if index==9 else 'STEP_DONE')
            self.assertFalse(done['permit'])
            self.assertEqual(done['action_id'],a['action_id'])
            self.assertEqual(done['index'],min(index+1,9))
            self.assertEqual(done['complete'],index==9)

    def test_d2_must_stop_and_arrive(self):
        for stopped,err_m,err_deg in [(False,0.,0.),(True,.08001,0.),(True,.01,5.01)]:
            d=self.task()
            d.tick(0,True)
            d.tick(100,True)
            bad=d.tick(200,stopped,done=True,error_m=err_m,error_deg=err_deg)
            self.assertEqual((bad['status'],bad['permit'],bad['reason']),('REVIEW',False,'arrival_unconfirmed'))
            self.assertFalse(d.tick(300,True)['permit'])

    def test_d3_duplicate_and_conflict(self):
        d=self.task()
        d.tick(0,True)
        d.tick(100,True)
        duplicate=d.tick(100,True)
        self.assertEqual((duplicate['status'],duplicate['permit'],duplicate['effects']),
                         ('DUPLICATE',False,[]))
        self.assertEqual(d.tick(100,True,occupied=True)['status'],'REVIEW')
        self.assertFalse(d.tick(200,True)['permit'])

    def test_d3_restart(self):
        with tempfile.TemporaryDirectory() as td:
            db=str(Path(td)/'checkpoint.db')
            d=self.task(db=db)
            d.tick(0,True)
            d.tick(100,True)
            d.close()
            d=self.task(db=db)
            self.assertEqual(d.tick(100,True)['status'],'DUPLICATE')
            self.assertEqual(d.tick(200,True)['reason'],'restart_check')

    def test_d4_reappearance(self):
        d=self.task()
        d.tick(0,True)
        d.tick(100,True)
        self.assertIn('STOP',d.tick(200,False,person=True)['effects'])
        self.assertFalse(d.tick(300,True,visible=False)['permit'])
        self.assertFalse(d.tick(400,True)['permit'])
        self.assertFalse(d.tick(500,True,occupied=True)['permit'])
        for t in range(600,2600,100):
            r=d.tick(t,True,clearance_confirmed=True)
            self.assertEqual(r['reason'],'wait_clear')
            self.assertFalse(r['permit'])
        self.assertFalse(d.tick(2599,True,clearance_confirmed=True)['permit'])
        r=d.tick(2600,True,clearance_confirmed=True)
        self.assertTrue(r['permit'])
        self.assertIn('RESUME',r['effects'])

    def test_d4_rolling(self):
        d=self.task()
        d.tick(0,True)
        d.tick(100,True)
        d.tick(200,False,person=True)
        for t in range(400,2400,200):
            self.assertFalse(d.tick(t,False,clearance_confirmed=True)['permit'])
        self.assertEqual(d.tick(2400,False,clearance_confirmed=True)['reason'],'stop_unconfirmed')

    def test_d5_stale_and_link(self):
        for t,kw,reason in [(351,{},'observation_gap'),(200,dict(connected=False),'lost_connected'),
                           (200,dict(healthy=False),'lost_healthy')]:
            d=self.task()
            d.tick(0,True)
            d.tick(100,True)
            r=d.tick(t,False,**kw)
            self.assertEqual((r['reason'],r['status'],r['permit']),(reason,'REVIEW',False))
            self.assertIn('STOP',r['effects'])
            self.assertFalse(d.tick(t+100,True)['permit'])

    def test_d5_timeout(self):
        d=self.task()
        d.tick(0,True)
        d.tick(250,True)
        for t in range(500,30250,250):
            self.assertTrue(d.tick(t,False,clearance_confirmed=True)['permit'])
        self.assertTrue(d.tick(30249,True)['permit'])
        self.assertEqual(d.tick(30250,True,done=True,error_m=.0,error_deg=.0)['reason'],'action_timeout')

    def test_d6_exclusive(self):
        with tempfile.TemporaryDirectory() as td:
            db=str(Path(td)/'checkpoint.db')
            d=self.task(db=db)
            d.tick(0,True)
            other=self.task('B',db)
            self.assertEqual(other.tick(100,True)['reason'],'route_busy')

    def test_d6_invalid_counts(self):
        for counts in ([0,1,1,1],[1,1,1],[1,1,1,1,1],[True,1,1,1],[40,2,2,2]):
            with self.assertRaises(ValueError):
                self.task(counts=counts)
        self.assertEqual(len(self.task(counts=[42,1,1,1]).steps),48)

    def test_d7_snapshot(self):
        self.assertTrue(callable(getattr(Dispatch,'snapshot',None)),'missing offline ledger export')
        with tempfile.TemporaryDirectory() as td:
            db=Path(td)/'checkpoint.db'
            d=self.task()
            d.tick(0,True)
            d.tick(100,True)
            d.snapshot(db)
            with self.assertRaises(FileExistsError):
                d.snapshot(db)
            resumed=self.task(db=str(db))
            self.assertEqual(resumed.tick(100,True)['status'],'DUPLICATE')
            self.assertEqual(resumed.tick(200,True)['reason'],'restart_check')

    def test_d8_evidence_required(self):
        d=self.task()
        d.tick(0,True)
        d.tick(100,True)
        with self.assertRaises(ValueError):
            d.tick(200,True,done=True)

    def test_d8_pose_loss(self):
        import inspect
        self.assertIn('pose_ok',inspect.signature(Dispatch.tick).parameters)
        d=self.task()
        d.tick(0,True)
        d.tick(100,True)
        self.assertEqual(d.tick(200,False,pose_ok=False)['reason'],'lost_pose_ok')
        self.assertFalse(d.tick(300,True)['permit'])

    def test_d9_independent_clearance(self):
        import inspect
        self.assertIn('clearance_confirmed',inspect.signature(Dispatch.tick).parameters)
        d=self.task()
        d.tick(0,True)
        d.tick(100,True)
        d.tick(200,False,person=True)
        for t in range(300,2500,100):
            r=d.tick(t,True)
            self.assertFalse(r['permit'])
            self.assertEqual(r['reason'],'await_clearance')
        for t in range(2500,4500,100):
            self.assertFalse(d.tick(t,True,clearance_confirmed=True)['permit'])
        self.assertTrue(d.tick(4500,True,clearance_confirmed=True)['permit'])

    def test_d10_validated_local_provider(self):
        import sqlite3,json
        from contextlib import closing
        d=self.task(counts=[2,1,2,2])
        d.tick(0,True)
        issued=d.tick(100,True)
        d.tick(200,True,done=True,error_m=.07,error_deg=3.8)
        with tempfile.TemporaryDirectory() as td:
            db=Path(td)/'ledger.sqlite'
            d.snapshot(db)
            with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as readonly:
                answers=[json.loads(row[0]) for row in readonly.execute('SELECT answer FROM events ORDER BY rowid')]
        self.assertEqual(len(answers),3)
        self.assertTrue(all(row['offline'] for row in answers))
        plan,start,receipt=answers
        self.assertEqual(plan['model']['selected'],'local_rules')
        self.assertEqual(plan['model']['command']['steps'],plan['request']['allowed'])
        self.assertEqual(plan['request']['robot'],'P30W')
        self.assertEqual(start['adapter'],'sim_wheel_legged')
        self.assertEqual(receipt['feedback']['action_id'],issued['action_id'])
        self.assertEqual(receipt['feedback']['error_m'],.07)
        self.assertEqual(receipt['feedback']['error_deg'],3.8)

    def test_d11_pending_receipt(self):
        d=self.task()
        d.tick(0,True)
        d.tick(100,True)
        r=d.tick(200,True,person=True,done=True,error_m=.02,error_deg=1.3)
        self.assertEqual((r['permit'],r['index'],r['status']),(False,0,'HOLD'))
        for t in range(400,2400,200):
            self.assertFalse(d.tick(t,True,clearance_confirmed=True)['permit'])
        r=d.tick(2400,True,clearance_confirmed=True)
        self.assertEqual((r['permit'],r['index'],r['status']),(False,1,'STEP_DONE'))

    def test_d12_completed_replay(self):
        with tempfile.TemporaryDirectory() as td:
            db=str(Path(td)/'runs.db')
            d=self.task(db=db)
            d.tick(0,True)
            for i in range(7):
                a=d.tick(100+i*200,True)
                self.assertEqual(a['status'],'ACCEPTED')
                r=d.tick(200+i*200,True,done=True,error_m=.03,error_deg=.2)
            self.assertTrue(r['complete'])
            d.close()
            restarted=self.task(db=db)
            self.assertEqual(restarted.tick(0,True)['status'],'DUPLICATE')
            r=restarted.tick(1500,True)
            self.assertTrue(r['complete'])
            self.assertFalse(r['permit'])
            self.assertEqual(r['effects'],[])

    def test_d13_bad_inputs(self):
        d=self.task()
        d.tick(0,True)
        d.tick(100,True)
        for overrides in [dict(visible=1),dict(clearance_confirmed=1),dict(done=2),
                          dict(done=True,error_m=float('nan'),error_deg=.02),
                          dict(done=True,error_m=.01,error_deg=-1.)]:
            with self.assertRaises(ValueError):
                d.tick(200,True,**overrides)
