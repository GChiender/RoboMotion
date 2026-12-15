import unittest
from s2r_rgb import clocks as c
class Clocks(unittest.TestCase):
    def test_two_inputs(self):
        self.assertTrue(callable(c.combine))
        a=dict(camera='video0',boot=0,v4l2_ns=1,board_ns=1,host_ns=6)
        b=dict(camera='video2',boot=0,v4l2_ns=50_000_001,board_ns=3,host_ns=5)
        rec=c.combine(0,[a,b],10.)
        self.assertEqual((rec['board_ns'],rec['host_ns'],rec['paired']),(3,6,True))
        self.assertFalse(c.combine(1,[b],2.)['paired'])
        for rows in ([b,a],[a,a],[a,dict(b,boot=1)],[a,dict(b,v4l2_ns=50_000_002)]):
            with self.assertRaises(ValueError):c.combine(2,rows,3.)
    def test_causal(self):
        self.assertTrue(callable(c.index))
        self.assertEqual(c.index([10,12,15],[11,14,20],15,16,4),(1,'ok'))
        self.assertEqual(c.index([10,12,15],[11,14,20],10,20,4),(0,'ok'))
        self.assertEqual(c.index([10,12,15],[11,14,20],9,20,4),(None,'uncovered'))
        self.assertEqual(c.index([10,18,20],[11,19,21],11,20,4),(None,'gap'))
        self.assertEqual(c.index([10,12,15],[11,14,20],15,21,4),(None,'uncovered'))
