import unittest
from s2r_hipphase.frame_chain import Clock, Packet, review
M=10**6
START=4000
def captures(s):
    return [dict(ms=s+i,version=0,reading='open') for i in (0,100,200)]
def packets():
    return {i:Packet(START+i,(START+i+100)*M,0.,0.) for i in range(-2400,7000,100)}
def run(seq=None,changes=(),lag=50,link=100,begin=START):
    seq=packets() if seq is None else seq
    return review('order',begin,captures(begin),list(seq.values()),changes,None,lag,link)
class TestCausal(unittest.TestCase):
    def test_good_grid(self):
        self.assertEqual(run()[0]['decision'],'go')
    def test_early_read(self):
        seq=packets()
        seq[0]=Packet(START,(START+100)*M+1,0.,0.)
        self.assertEqual(run(seq)[0]['used_ms'],'120,200,300')
    def test_age(self):
        seq=packets()
        seq[0]=Packet(START,(START+120)*M+1,0.,0.)
        self.assertEqual(run(seq)[0]['decision'],'hold')
    def test_missing(self):
        seq=packets()
        del seq[100]
        self.assertEqual(run(seq)[0]['decision'],'hold')
    def test_retry(self):
        seq=packets()
        del seq[100]
        self.assertEqual(run(seq,begin=START+1000)[0]['decision'],'hold')
        self.assertEqual(run(seq,begin=START+2600)[0]['decision'],'go')
    def test_outage(self):
        self.assertEqual(run({i:r for i,r in packets().items() if i<300})[0]['decision'],'hold')
    def test_bias(self):
        seq=packets()
        for a,b,ok in [(1.5,1.5,'go'),(1.51,1.51,'hold'),(-1.51,-1.51,'hold'),(.61,0.,'hold'),(float('nan'),0.,'hold')]:
            seq[400]=Packet(START+400,(START+500)*M,a,b)
            self.assertEqual(run(seq)[0]['decision'],ok)
    def test_map(self):
        self.assertEqual(run(changes=(START+601,))[0]['decision'],'go')
        self.assertEqual(run(changes=(START+600,))[0]['decision'],'hold')
        self.assertEqual(run(changes=(START+500,START+599))[0]['decision'],'hold')
        self.assertEqual(run(lag=100,link=200)[0]['decision'],'go')
        self.assertEqual(run(lag=101)[0]['decision'],'hold')
        self.assertEqual(run(link=201)[0]['decision'],'hold')
    def test_later_packet_does_not_affect_commit(self):
        seq=packets()
        seq[500]=Packet(START+500,(START+600)*M+1,2.,2.)
        self.assertEqual(run(seq)[0]['decision'],'go')
    def test_no_future(self):
        c=Clock()
        with self.assertRaises(ValueError):c.step(0,Packet(0,1,0.,0.))
    def test_bad_tick(self):
        c=Clock()
        c.step(0,None)
        with self.assertRaises(ValueError):c.step(40,None)
