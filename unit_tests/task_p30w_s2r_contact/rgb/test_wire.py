import unittest
from s2r_contact.rgb_wire import cadence,budget
class Wire(unittest.TestCase):
    def test_next_frame(self):
        self.assertEqual(cadence([10,17,22],[18,23,90]),[1,1])
        with self.assertRaises(ValueError):cadence([10,9],[11,12])
    def test_budget(self):
        self.assertEqual(budget(100000000,300000000,1500),49998500)
        self.assertLess(budget(100000000,350000000,10),0)
