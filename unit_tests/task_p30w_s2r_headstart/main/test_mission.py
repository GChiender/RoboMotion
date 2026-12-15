import unittest
from s2r_headstart.mission import drive
def ok(s):
    return dict(site=s,device=False,qualified=1,panels=3,approved=3,completed=1,unknown=0,restarts=1,
      prior_both=1,timing='ahead',terminal='complete',fault_ms=None,pending_capture=0)
class Missions(unittest.TestCase):
    orders=dict(V702='ahead',V703='ahead',V705='ahead')
    def test_all(self):
        m=drive(self.orders,ok)
        self.assertEqual([x['site'] for x in m['results']],list(self.orders))
        self.assertEqual(m['state'],'COMPLETED')
        self.assertEqual(len(m['events']),6)
        self.assertEqual(m['unfinished'],[])
    def test_partial(self):
        log=[]
        def run(site):
            if site=='V702':return ok(site)
            if site=='V705':self.fail()
            return dict(ok(site),qualified=0,approved=1,panels=1,completed=0,terminal='image_deadline',fault_ms=400)
        m=drive(self.orders,run,log.append)
        self.assertEqual(m['state'],'REVIEW')
        self.assertEqual(m['pending'],['V705'])
        self.assertEqual(m['unfinished'],[2,3])
        self.assertEqual(m['events'],log)
        self.assertEqual(log[-1]['action'],'REVIEW')
    def test_faults(self):
        for k,x in [('qualified',True),('unknown',1),('approved',2),('panels',1),('pending_capture',1),
               ('site','V703'),('device',True),('prior_both',0),('fault_ms',0),('timing','stall')]:
            m=drive(self.orders,lambda s:dict(ok(s),**{k:x}))
            self.assertEqual(m['state'],'REVIEW')
            self.assertEqual(m['pending'],['V703','V705'])
    def test_unavailable(self):
        def faulty(s):raise TimeoutError('example')
        m=drive(self.orders,faulty)
        self.assertEqual(m['state'],'REVIEW')
        self.assertEqual(m['unfinished'],[1,2,3])
        self.assertEqual(m['error'],dict(site='V702',kind='TimeoutError'))
    def test_empty(self):
        with self.assertRaises(ValueError):drive({},ok)
    def test_inconsistent_slots(self):
        for slots in [[1,2,2],[1,3],[1,2,4],[True,2,3]]:
            m=drive(self.orders,lambda s:dict(ok(s),within_slots=slots))
            self.assertEqual(m['state'],'REVIEW')
    def test_pose_exceptions(self):
        m=drive(self.orders,lambda s:dict(ok(s),approved=2,within_slots=[1,3]))
        self.assertEqual(m['unfinished'],[2])
