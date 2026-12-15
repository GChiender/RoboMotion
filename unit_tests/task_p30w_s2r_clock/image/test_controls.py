import unittest,numpy as np
from s2r_clock import image_controls as ctl

class TestEffective(unittest.TestCase):
    def test_relative(self):
        # Shift sign is video0 minus video2 after accounting for their recorded timestamps.
        x=np.arange(30,dtype=np.int64)*100_000_000
        y=x-5_000_000
        rate=np.zeros(29)
        rate[9:19]=.73
        use=np.zeros(29,bool);use[5:-5]=True
        self.assertEqual(ctl.pair(x,rate,y,rate,use),(-5,5))
    def test_no_spurious_solution(self):
        x=np.arange(30,dtype=np.int64)*100_000_000
        use=np.zeros(29,bool);use[5:-5]=True
        self.assertEqual(ctl.pair(x,np.ones(29),x,np.ones(29),use),(None,None))
