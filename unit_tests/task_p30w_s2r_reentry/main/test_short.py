import unittest
from copy import deepcopy
from s2r_reentry import short
class Route(unittest.TestCase):
    def test_move(self):
        legs=[[[1.85,5.1],[1.9,4.6],[2.,4.6]],[[3.,6.]]]
        orig=deepcopy(legs)
        short.move([1.8,5.6],legs)
        self.assertEqual(legs[0][1:],orig[0][1:])
        self.assertEqual(legs[1:],orig[1:])
        self.assertAlmostEqual(legs[0][0][1],5.3)
        self.assertAlmostEqual(legs[0][0][0],1.83)
    def test_refuse(self):
        for p in [[.3,0],[.5,.1],[-.5,0],[0,0]]:
            with self.assertRaises(ValueError):short.move([0,0],[[p,[1,0]]])
