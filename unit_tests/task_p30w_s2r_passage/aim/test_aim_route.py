import math
import unittest
from s2r_passage import aim_route as r

class ApproachPath(unittest.TestCase):
    def setUp(self):
        self.scene={'size':[9,8],'boxes':[]}
        self.leg=[[3.,4.],[4.5,4.],[5.,4.]]
    def test_length(self):
        path,reason=r.proposal(self.scene,self.leg)
        self.assertEqual(len(path),3)
        self.assertEqual(path[0],self.leg[0])
        self.assertEqual(path[2],self.leg[2])
        self.assertAlmostEqual(math.dist(*path[-2:]),1.6)
        self.assertAlmostEqual(path[1][1],4.)
        self.assertEqual(reason,'extended')
    def test_obstacle(self):
        scene=dict(self.scene,boxes=[[3.35,4.7,3.45,4.9,1.2]])
        self.assertEqual(r.proposal(scene,self.leg)[0],self.leg)
    def test_reversal(self):
        for leg in ([[4,3],[4.5,4],[5.,4]],[[3.,4],[4.,4],[5.,4]],self.leg[1:]):
            self.assertEqual(r.proposal(self.scene,leg)[0],leg)
    def test_invalid(self):
        self.assertRaises(ValueError,r.proposal,self.scene,[[2,4],[4,4],[4,4]])
