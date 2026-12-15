import unittest
from s2r_contact.rgb_play import record,check_arrivals
class Delivery(unittest.TestCase):
    def test_detection(self):
        a,b={'people':[{'x':4}]},{'people':[{'x':5}]}
        self.assertNotEqual(record(a),record(b))
        self.assertEqual(record([a,b]),record([a,b]))
        with self.assertRaises(ValueError):record({'x':float('nan')})
    def test_clock(self):
        check_arrivals([10,12],[10,13],[11,14],[13,15],16,[17,17],[19,21],22)
        with self.assertRaises(ValueError):
            check_arrivals([10,12],[10,13],[11,12],[13,15],16,[17,17],[19,21],22)
        with self.assertRaises(ValueError):
            check_arrivals([10,12],[10,13],[11,14],[13,15],14,[17,17],[19,21],22)
