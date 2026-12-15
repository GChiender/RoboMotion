import unittest,numpy as np
from s2r_crossing import metrics as m
from s2r_crossing.experiment import deliver,packets
from s2r_crossing.interlock import Receiver

class Score(unittest.TestCase):
    def test_fractional_boundary(self):
        mask=np.zeros(500,bool);mask[5]=True
        self.assertEqual(m.lead(mask,619.5,1200),499.5)
        self.assertEqual(m.lead(mask,620,1200),500)
        mask[38]=True
        self.assertLess(m.lead(mask,720,1200),0)
    def test_no_truncated(self):
        with self.assertRaises(ValueError):m.lead(np.zeros(10,bool),600,1200)
    def test_medium(self):
        cfg=dict(start=5000-1400,at=1400,target=True,side=-1)
        read=deliver(packets('U801',cfg,'medium'))
        rx=Receiver('U801',duplicate=False)
        changes=[]
        previous=True
        for t in range(0,10000,20):
            now=rx.step(t,read(t))
            if now!=previous:changes.append(t)
            previous=now
            self.assertIsNone(rx.fault)
        self.assertEqual(changes,[3600,6540,7640,9100])
    def test_gap_overrun(self):
        g=Receiver('U801')
        self.assertTrue(g.step(0,[('U801',-100,-20,False,'ok')]))
        self.assertFalse(g.step(40,[('U801',-50,30,False,'ok')]))
    def test_sequence(self):
        g=Receiver('U801')
        self.assertFalse(g.step(0,[('U801',-100,-20,True,'ok')]))
        self.assertFalse(g.step(20,[]))
        self.assertFalse(g.step(40,[('U801',-100,-20,False,'ok')]))
        self.assertEqual(g.fault,'packet')
