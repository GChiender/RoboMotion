from unittest import TestCase
from s2r_watch.order import OrderedGate
from test_gate import step


class Timeline(TestCase):
    def test_reject_order(self):
        for change in [dict(serial=35),dict(range_ms=2900),dict(age_ms=225),
                       dict(serial=29,age_ms=125),dict(serial=-1),dict(serial=28)]:
            g=OrderedGate()
            for t in range(0,3000,20):
                self.assertFalse(step(g,t))
            self.assertFalse(step(g,3000,**change),change)
            self.assertEqual(g.phase,'review')
            self.assertFalse(step(g,3020))

    def test_tolerate_guard_margin(self):
        g=OrderedGate()
        for t in range(0,3020,20):
            self.assertEqual(step(g,t,age_ms=100.+(t%100)+.02*((t//100)%2)),t==3000)
