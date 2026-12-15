import unittest
from s2r_split.clock import resolution
class RenderTest(unittest.TestCase):
    def test_registered(self):
        self.assertEqual([resolution(k) for k in ['point','area','prior','pilot']],[1,2,1,2])
    def test_unknown(self):
        with self.assertRaises(ValueError):resolution('native')
