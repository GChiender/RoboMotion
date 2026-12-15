import unittest
from s2r_dispatch.spin import good
class Spin(unittest.TestCase):
    def test_cross(self):
        self.assertFalse(good([(.04,.04,0.)]*26))
        self.assertFalse(good([(.051,0.,0.)]+[(0.,0.,0.)]*25))
    def test_still(self):
        self.assertTrue(good([(.03,0.,.04)]*26))
    def test_missing(self):
        self.assertFalse(good([(0,0,0)]*25))
