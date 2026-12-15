import unittest
from s2r_margin.timing import Pair, M
from s2r_frontier.eye_gate import Recovery as IntentGate


def photo(ms, rate=0., lag=0):
    t=(ms-lag)*M
    k=(ms-lag)//100
    return Pair((k,k),(t,t),(0,0),(t,t),(str(k)+'a',str(k)+'b'),(rate,rate))


def feed(g,end=1000,start=0,lost=(),turn=True,move=None):
    for ms in range(start,end+1,5):
        g.sample(ms*M,ms*M,.2 if turn and ms<=100 else 0.)
        g.command(ms*M,.1 if ms==move else 0.)
        if ms%100==0 and ms not in lost:
            g.pair(ms*M,photo(ms,10 if turn and ms==100 else 0.))
    return g


class Event(unittest.TestCase):
    def test_after_loss(self):
        g=feed(IntentGate(),lost=(400,))
        self.assertEqual(g.check(1000*M),('quiet',True))
        self.assertEqual(g.check(1001*M),('quiet',False))

    def test_filtered(self):
        self.assertFalse(feed(IntentGate(),turn=False).check(1000*M)[1])
        self.assertFalse(feed(IntentGate(),move=600).check(1000*M)[1])
        self.assertTrue(feed(IntentGate(),end=2100).check(2100*M)[1])
        self.assertFalse(feed(IntentGate(),end=2100).check(2100*M+1)[1])

    def test_fresh_support(self):
        g=feed(IntentGate(),end=900,lost=(400,))
        self.assertEqual(g.check(900*M),('short',False))
        feed(g,start=905,end=1000)
        self.assertTrue(g.check(1000*M)[1])

    def test_command_silence(self):
        g=feed(IntentGate(),end=500)
        for k in range(505,601,5):g.sample(k*M,k*M,0.)
        g.command(600*M,0.)
        g.pair(600*M,photo(600))
        self.assertFalse(g.check(600*M)[1])
