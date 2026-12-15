import unittest
import numpy as np
from s2r_watch import evaluate,phase,replay


class Metric(unittest.TestCase):
    def test_forbid_during_partial_interval(self):
        xx=np.zeros(42);mm=np.zeros((42,3))
        self.assertFalse(evaluate.settled(499.5,xx,xx,xx,mm))
        self.assertTrue(evaluate.settled(500.,xx,xx,xx,mm))
        for a in [xx,mm]:
            a[25]=.051
            self.assertTrue(evaluate.settled(500.,xx,xx,xx,mm))
            self.assertFalse(evaluate.settled(500.5,xx,xx,xx,mm))
            a[25]=0

    def test_all_25_intervals(self):
        xy=np.full(40,.01);spin=np.full(40,.05)
        on=np.zeros(40);cmd=np.zeros((40,3))
        self.assertTrue(evaluate.settled(600.,xy,spin,on,cmd))
        for a in (xy,spin,cmd,on):
            b=a[5].copy()
            a[5]=.051
            self.assertFalse(evaluate.settled(600.,xy,spin,on,cmd))
            a[5]=b
        self.assertFalse(evaluate.settled(900.,xy,spin,on,cmd))

    def test_selection(self):
        self.assertEqual(replay.key('N413','after'),'watch')
        self.assertEqual(replay.key('N417','reopen','base'),'control')
        self.assertEqual(replay.key('N418','open','base'),'prior')
        for job in [('N419','open'),('N415','../'),('N415','open','live')]:
            with self.assertRaises(ValueError):replay.key(*job)

    def test_shift(self):
        self.assertEqual(phase.SHIFT['matched'],3000-200)
        self.assertEqual([v-2800 for v in phase.SHIFT.values()],[0,600,1200])
        self.assertGreaterEqual(phase.MS,3071+255*11+max(phase.SHIFT.values())+3980)

    def test_review_cannot_pass_truncated(self):
        with self.assertRaises(ValueError):
            evaluate.partial(np.zeros((81,7)),{},dict(reason='complete'),np.zeros((2,20)),None)
