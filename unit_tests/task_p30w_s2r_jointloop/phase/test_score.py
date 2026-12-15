import unittest
import numpy as np
from s2r_jointloop.phase_score import meanpast,events,pieces,joined

class Score(unittest.TestCase):
    def test_boundaries(self):
        t=(np.arange(50)+1)*2000000
        x=np.arange(50,dtype=float)[:,None]
        y=meanpast(t,x,t[[9,19,29]])
        np.testing.assert_allclose(y[:,0],[4.5,14.5,24.5])
        x[30:]=-20.
        np.testing.assert_array_equal(y,meanpast(t,x,t[[9,19,29]]))
    def test_events(self):
        t=np.arange(36)*2000000
        z=np.r_[np.zeros(12),np.ones(12)*100,np.zeros(12)]
        a=events(t,z)
        self.assertEqual(a.tolist(),[24000000])
        self.assertEqual(len(events(t,z*0)),0)
    def test_average(self):
        a=np.ones((200,16));a[:,2]=0.
        z=pieces(a,2*a)
        j=joined(z,[0,1,2])
        self.assertAlmostEqual(j['rmse']**2,2/3)
        self.assertAlmostEqual(j['bias_pct'],100.)
