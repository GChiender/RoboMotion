import unittest
import numpy as np
from s2r_mission.still_novelty import novelty

class Regional(unittest.TestCase):
    def setUp(self):
        self.x=np.ones((3600,10),dtype=np.int8)
    def test_S16_same(self):
        self.assertEqual(novelty(self.x,self.x),0.)
    def test_S17_subset(self):
        y=self.x.copy();y[:,5:]=0
        self.assertEqual(novelty(self.x,y),0.)
        self.assertEqual(novelty(y,self.x),0.)
    def test_S18_sign(self):
        self.assertEqual(novelty(-self.x,self.x),1.)
    def test_S19_sparse(self):
        self.assertIsNone(novelty(self.x,self.x*0))
    def test_S20_inset(self):
        y=self.x.copy();y[:900]*=-1
        self.assertEqual(novelty(self.x,y),0.)
