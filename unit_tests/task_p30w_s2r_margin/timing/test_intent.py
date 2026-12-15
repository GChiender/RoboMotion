import unittest
from s2r_margin.timing_intent import IntentGate
from s2r_margin.timing import M


class Intent(unittest.TestCase):
    def test_order(self):
        g=IntentGate()
        g.command(556*M,.1)
        with self.assertRaises(ValueError):
            g.command(555*M,.0)
