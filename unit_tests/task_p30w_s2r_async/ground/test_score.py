import unittest
import numpy as np
from s2r_async.ground_score import check,spans,yaw

class Envelope(unittest.TestCase):
    def test_peak(self):
        z=np.zeros((1001,13))
        z[:,3]=1
        z[410,11]=.04
        z[410,10]=.04
        x=check(z,2000,([0.,0.],0.))
        self.assertEqual(x['strict'],0)
        self.assertEqual(x['peak_ms'],1705)
        self.assertEqual(x['sample_xyz'],0.)
        z[410,10]=.029
        self.assertEqual(check(z,2000,None)['strict'],1)
    def test_spans(self):
        t=np.arange(6)*20
        self.assertEqual(spans(t,[0,1,1,0,0,1]),[(20,40),(100,100)])
        self.assertEqual(spans(t,[0]*6),[])
    def test_heading(self):
        a=np.array([0.,0.,0.,np.cos(.1),0.,0.,np.sin(.1)])
        self.assertAlmostEqual(yaw(a),.2)
