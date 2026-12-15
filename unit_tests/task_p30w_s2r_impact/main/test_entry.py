import unittest,math
from s2r_impact.entry import limit,clear
class Entry(unittest.TestCase):
    def test_vector(self):
        self.assertAlmostEqual(limit('slow',(1.2,4),(1.2,4),[.12,-.16,.3])[0],.06)
        self.assertAlmostEqual(limit('slow',(1.2,4),(1.2,4),[.12,-.16,.3])[1],-.08)
    def test_boundary(self):
        self.assertEqual(limit('creep',(1.6,4),(1.2,4),[.2,0,.4]),[.06,0.,.4])
        self.assertEqual(limit('mid',(1.600001,4),(1.2,4),[.2,0,.4]),[.2,0,.4])
    def test_heading_only(self):
        self.assertEqual(limit('slow',(1.2,4),(1.2,4),[0.,0.,-.65]),[0.,0.,-.65])
    def test_other_leg(self):
        self.assertEqual(limit('slow',(1.2,4),(1.3,4),[.2,0,.1]),[.2,0,.1])
    def test_invalid(self):
        with self.assertRaises(ValueError):limit('wide',(math.nan,0),(1.2,4),[.2,0,.4])
    def test_sensor(self):
        self.assertFalse(clear('wide',(0,0,0),(1,1.10)))
        self.assertTrue(clear('slow',(0,0,0),(1,1.11)))
        self.assertTrue(clear('prior',(0,0,0),(1,.85)))
        self.assertFalse(clear('prior',(0,0,0),(1,.84)))
    def test_rotation(self):
        self.assertFalse(clear('mid',(0,0,math.pi/2),(-1.0,1)))
    def test_none(self):
        self.assertTrue(clear('wide',(0,0,0),None))
    def test_invalid_sensor(self):
        self.assertFalse(clear('wide',(0,0,0),(math.nan,.4)))
