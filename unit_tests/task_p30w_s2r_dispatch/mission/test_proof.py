import unittest
from types import SimpleNamespace as N
from s2r_dispatch.proof import Range,qualified

class Evidence(unittest.TestCase):
    def test_seed(self):
        self.assertFalse(Range().read(0,True))
    def test_deny_now(self):
        q=Range()
        for t in range(0,200,20):q.read(t,True)
        self.assertFalse(q.read(200,False))
    def test_delayed_veto(self):
        q=Range()
        for t in range(0,200,20):q.read(t,True)
        self.assertTrue(q.read(200,True))
        q.read(240,False)
        self.assertFalse(q.read(300,True))
    def test_deadline(self):
        q=Range()
        for t in range(0,220,20):q.read(t,True)
        self.assertTrue(q.read(300,True,False))
        self.assertFalse(q.read(320,True,False))
    def test_no_carryover(self):
        q=Range()
        for t in range(0,220,20):q.read(t,True)
        self.assertFalse(q.read(220,None))
    def test_stale_or_conflict(self):
        m=N(stop=True,fault=None,last=400,peak=.009,spin=.045)
        clean=dict(age_ms=100,safe_to_continue=True,conflict=False,allow=True)
        self.assertTrue(qualified(400,m,clean))
        for k,v in [('age_ms',151),('age_ms',-1),('allow',False),('conflict',True),('safe_to_continue',False)]:
            self.assertFalse(qualified(400,m,dict(clean,**{k:v})))
        self.assertFalse(qualified(420,m,clean))
    def test_stop(self):
        good=dict(age_ms=100,safe_to_continue=True,conflict=False,allow=True)
        ok=dict(stop=True,fault=None,last=400,peak=.01,spin=.05)
        for k,v in [('stop',False),('fault','imu'),('peak',.01001),('spin',.05001),('peak',float('nan'))]:
            self.assertFalse(qualified(400,N(**dict(ok,**{k:v})),good))

class Arrival(unittest.TestCase):
    def test_exact_window(self):
        f=Range.window
        pts=[(i*20, (.08,0.,0.)) for i in range(26)]
        self.assertTrue(f(pts,500,(0.,0.,0.)))
        self.assertFalse(f(pts[1:],500,(0.,0.,0.)))
        self.assertFalse(f(pts,520,(0.,0.,0.)))
        self.assertFalse(f([(0,(.081,0,0))]+pts[1:],500,(0,0,0)))
        self.assertFalse(f([(0,(0,0,.1))]+pts[1:],500,(0,0,0)))
