import unittest,numpy as np
from s2r_camloop import audit as a

class Check(unittest.TestCase):
    def test_slot(self):
        p=[(7,-5_000_000,0,100_100_000,110_100_000,20),(8,96_000_000,101_000_000,204_000_000,214_000_000,10)]
        self.assertEqual(a.overruns(np.array(p),0)[0],225_000_020)
        self.assertEqual(a.overruns(np.array(p),11_000_000)[0],225_000_020)
        self.assertEqual(a.overruns(np.array(p),17_000_000)[0],245_000_020)
    def test_sign(self):
        p=np.array([[7,-1,0,1,2,0],[9,2,3,4,5,0]])
        with self.assertRaises(ValueError):a.overruns(p,0)
    def test_alarm(self):
        self.assertIsNone(a.first([False,False]))
        self.assertEqual(a.first([True,False]),0)
        self.assertEqual(a.first([False,False,True]),40)
class Brake(unittest.TestCase):
    def test_ramp(self):
        self.assertEqual(a.brake(np.array([0.,0.,-.06]),np.array([[0.,0.,-.02],[0.,0.,0.]])),(20,.02))
    def test_attention(self):
        for k in ([.01,0,0],[0,0,-.01],[0,0,.1]):
            with self.assertRaises(ValueError):a.brake(np.array([0,0,.05]),np.array([k,[0,0,0]]))
    def test_subset(self):
        q=np.repeat([[0.,0,0,1,0,0,0]],40001,axis=0)
        cfg=dict(at=1400,start=9200,reference=10600,distance=1.20,target=True,side=1,anchor=(0.,0.,0.))
        inside=a.zone.series(q,cfg)[0]>=0
        self.assertTrue(np.array_equal(a.prefix_zone(q[:21001],cfg),inside[:21001]))
