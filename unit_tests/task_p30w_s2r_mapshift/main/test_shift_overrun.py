from s2r_mapshift.overrun import projected
from unittest import TestCase
class Direction(TestCase):
    def test_negative(self):
        self.assertEqual(projected([[0,0],[4,0],[1,0],[2,0],[0,0]],[1,0]),(4.,5.))
    def test_forward(self):
        self.assertEqual(projected([[0,0],[-4,0],[-5,0]],[-1,0]),(0.,0.))
    def test_wrong_unit(self):
        with self.assertRaises(ValueError):projected([[0,0],[1,2]],[0,0])
