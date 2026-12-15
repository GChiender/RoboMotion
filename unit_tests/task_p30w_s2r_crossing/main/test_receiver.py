import unittest
from s2r_crossing.interlock import Receiver

def packet(ms,occupied=False,q='ok'):
    return ('U801',ms,ms+80,occupied,q)

class ReceiverTest(unittest.TestCase):
    def setUp(self):
        self.rx=Receiver('U801')
    def test_clear(self):
        self.assertTrue(self.rx.step(0,[packet(-100)]))
    def test_no_coverage(self):
        self.assertFalse(self.rx.step(0,[]))
        self.assertFalse(self.rx.step(20,[packet(-100)]))
    def test_delay(self):
        for msg in (packet(-50),packet(-200),packet(-100,False,'uncertain'),
                    ('other',-100,-20,False,'ok'),packet(-100,1),('U801',-100,-40,False,'ok')):
            self.assertFalse(Receiver('U801').step(0,[msg]))
    def test_missing(self):
        for ms in [-100,-150,0]:
            g=Receiver('U801')
            self.assertTrue(g.step(0,[packet(-100)]))
            for t in [20,40,60]:
                g.step(t,[])
            self.assertFalse(g.step(80,[packet(ms)]))
            self.assertIsNotNone(g.fault)
    def test_heartbeat(self):
        g=self.rx
        self.assertTrue(g.step(0,[packet(-100)]))
        self.assertTrue(g.step(20,[]))
        self.assertTrue(g.step(40,[]))
        self.assertFalse(g.step(60,[]))
    def test_gap(self):
        for t in range(0,1600,20):
            arrived=[packet(k,k in (-100,1000)) for k in range(-100,1600,50)
                     if (k==-100 and t==0) or t-20<k+80<=t]
            self.assertFalse(self.rx.step(t,arrived))
            self.assertIsNone(self.rx.fault)
    def test_release(self):
        for t in range(0,1480,20):
            arrived=[packet(k,k==-100) for k in range(-100,1600,50)
                     if (k==-100 and t==0) or t-20<k+80<=t]
            self.assertEqual(self.rx.step(t,arrived),t>=1340)
