import unittest
from s2r_jointloop.condition import drift,Replay
from s2r_traction.rgb_gate import MS


def row(i,when,person=False):
    return dict(batch=i,seq=i,stamp_ns=(when-45)*MS,ready_ns=when*MS,age_ns=45*MS,conversion_ns=0,
             early=[((when-12)*MS,True,'video0')] if person else [],alarm=person,people_risk=person,
             strict_links=True,invalid=[])


class Conditioning(unittest.TestCase):
    def test_drift(self):
        self.assertEqual(drift(9800),0.)
        self.assertAlmostEqual(drift(11500),.0325)
        self.assertAlmostEqual(drift(14000),.065)
    def test_noreuse(self):
        d=Replay([row(5,100),row(6,200)],[])
        self.assertTrue(d.tick(0)['admit'])
        self.assertTrue(d.tick(20)['invalid'])
        for t in range(40,120,20):self.assertFalse(d.tick(t)['admit'])
    def test_immediate(self):
        d=Replay([row(5,100),row(6,127,True)],[])
        self.assertFalse(d.tick(0)['block'])
        self.assertTrue(d.tick(20)['block'])
    def test_no_future(self):
        d=Replay([row(5,100),row(6,120)],[(121*MS,'gap')])
        d.tick(0)
        self.assertTrue(d.tick(20)['admit'])
        self.assertTrue(d.tick(40)['invalid'])
