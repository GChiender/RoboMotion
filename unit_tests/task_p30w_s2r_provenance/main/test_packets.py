import unittest
from test_monitor import C,packet
from s2r_provenance import guard
class Malformed(unittest.TestCase):
    def send(self,change):
        g=guard.Gate(C)
        for t in [0,20,40]:self.assertIsNone(g.step(t,packet(t)))
        eye=packet(60,False)
        change(eye)
        self.assertEqual(g.step(60,packet(60),eye),'stereo_invalid')
        self.assertEqual(g.step(80,packet(80)),'stereo_invalid')
    def test_no_payload(self):self.send(lambda e:e.pop('data'))
    def test_overflow(self):self.send(lambda e:e.update(data=[10**800]))
    def test_local_overflow(self):
        self.assertEqual(guard.Gate(C).step(0,dict(packet(0),data=[10**800,0])),'bad_xy')
