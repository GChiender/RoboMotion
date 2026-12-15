import unittest
from s2r_initial import guard_noise as n
from s2r_initial import guard as g

class Phase(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(n.shift(2199,30),(0.,0.,0.))
        self.assertNotEqual(n.shift(2200,-30),(0.,0.,0.))
        self.assertEqual(n.shift(2220,0),g.noise('jitter',2220))
        self.assertEqual(n.shift(2220,30),g.noise('jitter',2250))
