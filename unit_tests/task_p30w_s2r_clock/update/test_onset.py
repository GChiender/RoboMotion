import unittest
from s2r_clock.onset import difference

def hit(a,b):return dict(status='estimated',interval_ms=[a,b],delay_ms=b,channel='dq')


class Compare(unittest.TestCase):
    def test_cross(self):
        d=difference(hit(4,6),hit(6,8))
        self.assertEqual((d['delta'],d['lo'],d['hi'],d['inside']),(2,0,4,1))
    def test_uncertain(self):
        d=difference(hit(4,6),hit(8,10))
        self.assertEqual((d['delta'],d['lo'],d['hi'],d['inside']),(4,2,6,0))
    def test_outside(self):
        d=difference(hit(9,11),hit(0,3))
        self.assertEqual((d['delta'],d['lo'],d['hi'],d['inside']),(-8,-11,-6,0))
    def test_empty(self):
        for v in [dict(status='ambiguous_command'),dict(hit(1,2),channel='q')]:
            self.assertIsNone(difference(hit(4,6),v)['delta'])
