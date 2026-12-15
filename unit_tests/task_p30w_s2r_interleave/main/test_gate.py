import unittest
from s2r_interleave.audit import trigger
class Gate(unittest.TestCase):
    def test_conflict(self):
        with self.assertRaises(ValueError):trigger(100,200,None,200)
        with self.assertRaises(ValueError):trigger(100,None,None,None)
    def test_before_first(self):
        self.assertEqual(trigger(140,None,None,140),'image_deadline')
    def test_later(self):
        self.assertEqual(trigger(5600,5900,6200,5600),'image_deadline')
        self.assertEqual(trigger(5900,5700,None,5700),'camera_stuck')
        self.assertEqual(trigger(None,None,4300,4300),'hold_timeout')
        self.assertIsNone(trigger(None,None,None,None))
