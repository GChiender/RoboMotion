import os
from pathlib import Path
import unittest

from s2r_rgb.layout_plot import read


@unittest.skipUnless(os.getenv("NEW"), "set NEW to the P37-P42 trial directory")
class Plot(unittest.TestCase):
    def test_saved(self):
        rows = read(Path(os.environ['NEW']))
        self.assertEqual([f'P{i}' for i in range(37,43)], [r[0]['id'] for r in rows])
        self.assertEqual([12210,15340,11830,15050,14570,13600], [len(r[2]) for r in rows])
        self.assertAlmostEqual(rows[0][3][0],80.6225674)
        self.assertEqual((12320, 2), rows[0][1].shape)
        self.assertTrue(all(max(r[3])<120 for r in rows))
