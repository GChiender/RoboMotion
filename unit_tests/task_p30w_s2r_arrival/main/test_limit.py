import unittest
import numpy as np
from s2r_arrival import pulse

def run(angles):
    c=pulse.controller()('ramp');u=np.zeros((16,6));u[-4:,4:]=[8,60];history=[]
    for a in angles:
        c.observe(0.,0.,a,[0.,0.],0.)
        history.append(c.apply(np.zeros(3),np.full(4,14.),np.zeros(4),u)[-4:,2])
    return np.array(history)

class Pulse(unittest.TestCase):
    def test_still(self):
        y=run(np.arange(120)*.0008)
        self.assertFalse(y.any())
    def test_ends(self):
        y=run(np.arange(180)*.002)
        start=np.flatnonzero(y[:,0])[0]
        self.assertGreater(y[start:start+50,0].max(),1.)
        self.assertFalse(y[start+60:].any())
        self.assertLessEqual(abs(np.diff(y,axis=0)).max(),.120000001)
    def test_left_right(self):
        np.testing.assert_array_equal(run(-np.arange(120)*.002),-run(np.arange(120)*.002))
    def test_back(self):
        y=run(np.r_[np.arange(20)*.003,np.arange(20)[::-1]*.003])
        self.assertFalse(y.any())
