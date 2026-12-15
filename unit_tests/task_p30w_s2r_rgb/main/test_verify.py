import unittest
import numpy as np
from s2r_rgb import verify as v

class Replay(unittest.TestCase):
    def test_stopped_from_sample(self):
        self.assertTrue(callable(v.first_quiet))
        x=np.zeros((220,45));x[99,7]=.010001
        self.assertEqual(v.first_quiet(x,80),125)
        x[151,12]=.0501  # row 151 is the end of step 152, then 25 clean steps
        self.assertEqual(v.first_quiet(x,80),177)
        x[-1,8]=.02
        self.assertIsNone(v.first_quiet(x,80))
    def test_reject_early_report(self):
        self.assertTrue(callable(v.check_after))
        zero=np.zeros((75,3))
        e=[dict(ms=200,decision='HOLD',permit=False,effects=['STOP'])]
        self.assertTrue(v.check_after(e,10,zero))
        self.assertFalse(v.check_after([],10,zero))
        self.assertFalse(v.check_after([{**e[0],'permit':True}],10,zero))
        zero[11,0]=1e-14
        self.assertFalse(v.check_after(e,10,zero))
