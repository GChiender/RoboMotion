import unittest
import numpy as np
from s2r_initial import panel_verify as v

class Windows(unittest.TestCase):
    def test_no_shortcut(self):
        x=np.zeros((60,13));x[:,3]=1.
        self.assertTrue(v.stopped(x,30,59))
        x[5,7]=.2
        self.assertTrue(v.stopped(x,30,59))
        x[6,7]=.011
        self.assertFalse(v.stopped(x,30,59))
        x[6,7]=.0
        x[59,12]=.051
        self.assertFalse(v.stopped(x,30,59))
    def test_no_advancement(self):
        item=dict(ms=1000,status='REVIEW',index=4,permit=False,complete=False,
                  effects=['STOP','ALERT'],done=False)
        events=[dict(item,ms=t) for t in (1000,1200,1400,1600)]
        self.assertTrue(v.holds(events,1000,4))
        for bad in [dict(permit=True),dict(status='RUNNING'),dict(done=True),dict(index=5),
                    dict(effects=['ALERT']),dict(complete=True)]:
            self.assertFalse(v.holds(events[:1]+[dict(events[1],**bad)]+events[2:],1000,4))
        self.assertFalse(v.holds(events[1:],1000,4))
        self.assertFalse(v.holds(events[:2],1000,4))
