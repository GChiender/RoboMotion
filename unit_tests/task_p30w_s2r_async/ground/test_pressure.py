import unittest
from s2r_async import ground as g, ground_stress as s

class Stress(unittest.TestCase):
    def test_plan(self):
        self.assertEqual([s.mu(x) for x in [1.39,1.40,2.99,3.00]],[1.,.24,.24,1.])
        self.assertEqual(len(g.matrix(g.rooms())),80)
        with s.experiment():
            self.assertEqual(len(g.matrix(g.rooms())),8)
            self.assertEqual(g.SURF,{'SDW':(-2.25,True)})
        self.assertEqual(len(g.matrix(g.rooms())),80)
