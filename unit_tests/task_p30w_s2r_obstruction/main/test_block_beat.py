import unittest
from contextlib import closing
from s2r_obstruction.source import load
from s2r_obstruction.route import Job
from s2r_obstruction.world import Rig
class Heartbeat(unittest.TestCase):
    def test_nodata(self):
        log=[]
        plan=load()['P08'][2]['normal']['result']
        with closing(Job('drop',plan,log)) as g:
            g.tick(0,True);g.tick(200,True)
            self.assertEqual(g.tick(451,False),'REVIEW')
            self.assertEqual(log[-1]['reason'],'observation_gap')
    def test_forward(self):
        m,s,c=load()['P08']
        r=Rig('P08',s,[])
        events=[]
        with closing(Job('beat',c['normal']['result'],events)) as g:
            g.tick(0,True)
            r.idle()
            g.tick(r.ms,True)
            r.heartbeat=lambda:g.tick(r.ms,r.monitor.stop)
            self.assertIsNotNone(r.follow(0,g.route[0]))
            self.assertEqual(events[-1]['ms'],r.ms-200)
            self.assertTrue(g.tick(r.ms,r.monitor.stop,report=r.measure(g.route[0])[:2])=='STEP_DONE')
