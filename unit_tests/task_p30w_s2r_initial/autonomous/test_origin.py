import unittest
import numpy as np
from s2r_initial.autonomous_origin import active_ms
class Origin(unittest.TestCase):
    def test_trailing_previous_turn(self):
        v=dict(ticks=np.arange(9)*10_000_000,walking=np.array([1,1,1,0,0,0,1,1,1],bool))
        self.assertEqual(active_ms(v,10_000_000),50.)
    def test_missing(self):
        v=dict(ticks=np.arange(9)*10_000_000,walking=np.ones(9,bool))
        with self.assertRaises(ValueError):active_ms(v,10_000_000)
