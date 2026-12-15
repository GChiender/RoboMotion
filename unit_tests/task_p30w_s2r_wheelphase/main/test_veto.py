import unittest
from s2r_wheelphase.veto import trigger
class TestTrigger(unittest.TestCase):
    def setUp(self):self.row=dict(case='close',commit_ms=600,move_ms=800,onset_ms=901,capture_ms=920,stop_ms=940,reason='occupied')
    def test_causal(self):
        for t,val in [(900,''),(920,''),(940,'occupied'),(960,'occupied')]:self.assertEqual(trigger(t,self.row),val)
    def test_blind(self):
        self.row.update(case='blind',move_ms=-1,onset_ms=581,capture_ms=600,stop_ms=620)
        self.assertEqual(trigger(620,self.row),'occupied')
    def test_loss(self):
        self.row.update(case='occlusion',reason='unknown',move_ms=900)
        self.assertEqual(trigger(940,self.row),'unknown')
    def test_premature(self):
        self.row['stop_ms']=920
        with self.assertRaises(ValueError):trigger(920,self.row)
    def test_tick(self):
        with self.assertRaises(ValueError):trigger(941,self.row)
    def test_delayed(self):
        self.row['capture_ms']=900
        with self.assertRaises(ValueError):trigger(960,self.row)
    def test_arg(self):
        self.row['reason']=''
        with self.assertRaises(ValueError):trigger(960,self.row)
