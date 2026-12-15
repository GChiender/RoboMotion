import unittest
from s2r_transfer import pose_timeout as s
class Timeout(unittest.TestCase):
    def test_boundary(self):
        self.assertTrue(callable(getattr(s,'Monitor',None)))
        m=s.Monitor(60000)
        self.assertTrue(m.observe(0,{}))
        self.assertTrue(m.observe(60000,{3000:True}))
        self.assertTrue(m.observe(119800,{}))
        self.assertFalse(m.observe(120000,{}))
        self.assertFalse(m.observe(180000,{9000:True}))
        self.assertEqual(m.trip,120000)
        with self.assertRaises(ValueError):m.observe(120000,{})
    def test_future(self):
        self.assertTrue(callable(getattr(s,'Monitor',None)))
        m=s.Monitor(120000)
        self.assertTrue(m.observe(60000,{9000:True}))
        self.assertFalse(m.observe(120000,{9000:True}))
