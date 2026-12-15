import unittest
import numpy as np
from live_clock import previous, phase, advance


class BoardClock(unittest.TestCase):
    def test_no_future_feedback_or_negative_index(self):
        stamps=np.array([1796983184527779303,1796983184529779303],dtype=np.int64)
        self.assertEqual(previous(stamps,stamps[1]-1),0)
        self.assertEqual(previous(stamps,stamps[1]),1)
        self.assertIsNone(previous(stamps,stamps[0]-1))

    def test_no_extending_last_phase(self):
        spans=[('rise',12,189),('hold',189,290)]
        self.assertEqual(phase(spans,11),'init')
        self.assertEqual(phase(spans,189),'hold')
        self.assertEqual(phase(spans,290),'end')

    def test_freeze_and_resume(self):
        self.assertEqual(advance(.2,.04,1,True),.2)
        self.assertAlmostEqual(advance(.2,.04,.25,False),.21)
        self.assertLessEqual(advance(.2,10,1,False),.3+1e-12)
