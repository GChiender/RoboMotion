import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Tools/p30w_motion'))
from s2r_cycle.policy_phase import phase


class TestPhase(unittest.TestCase):
    def test_sine(self):
        t=np.arange(0.,9.,.02)
        a=np.cos(2*np.pi*2.1*t)
        b=3+2*np.cos(2*np.pi*2.15*t+.4)
        v=phase(t,a,b)
        self.assertIsInstance(v,dict)
        self.assertAlmostEqual(v['measured_hz'],2.1,places=3)
        self.assertAlmostEqual(v['predicted_hz'],2.15,places=3)
        self.assertAlmostEqual(v['advance_deg'],v['span_s']*.05*360,delta=1)

    def test_flat(self):
        t=np.arange(0.,9.,.02)
        with self.assertRaises(ValueError):
            phase(t,t*0,t*0)
