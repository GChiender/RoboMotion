import unittest
from s2r_provenance.drive_gate import gated


class TestGate(unittest.TestCase):
    def test_support(self):
        for sign in [1, -1]:
            speeds = [sign*.05, 3, 4, sign*.07]
            gap = [0, .02, .03, .002]
            self.assertAlmostEqual(gated(speeds, gap, 'pair'), sign*.06)
            self.assertAlmostEqual(gated(speeds, gap, 'hybrid'), sign*.03)
            self.assertAlmostEqual(gated(speeds, gap, 'reverse'), -sign*.03)

    def test_missing(self):
        self.assertEqual(gated([.1]*4, [0, .02, .03, .02], 'pair'), 0.)
        self.assertEqual(gated([.1, 2, 2, -.1], [0, .02, .03, 0], 'pair'), 0.)

    def test_all(self):
        self.assertAlmostEqual(gated([-.03]*4, [0]*4, 'agree'), -.03)
        self.assertEqual(gated([-.1, .4, .4, -.1], [0]*4, 'agree'), 0.)

    def test_shape(self):
        with self.assertRaises(ValueError):
            gated([.1]*4, [0, .02, .03], 'pair')

class TestSelect(unittest.TestCase):
    def test_guard(self):
        import numpy as np
        from s2r_provenance import drive_run as d
        data = {key:np.ones((7, 8)) for key in ('a', 'b', 'c')}
        data['a'][2,1] = .9
        data['b'][6,1] = .6
        self.assertEqual(d.selection(data, 'train')['selected'], 'mean')
        data['b'][2,-1] = 1.051
        self.assertFalse(d.selection(data, 'review', 'mean')['passes'])
        self.assertEqual(d.selection(data, 'review', 'gap')['selected'], 'gap')
