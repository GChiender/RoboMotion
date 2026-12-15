import unittest
from s2r_coast import atlas


class Atlas320(unittest.TestCase):
    def test_inventory(self):
        rows=atlas.collect()
        self.assertEqual(len(rows),320)
        self.assertEqual([sum(len(r['routes'])==k for r in rows) for k in range(3)], [256,32,32])
        self.assertEqual(len({r['grid_cm'] for r in rows}),320)
        self.assertTrue(all(r['en'].isascii() for r in rows))

    def test_dispatch(self):
        rows=atlas.collect()
        self.assertEqual(sum(r['dispatch']['passed'] for r in rows if r['site'].startswith('T7')),87)
        self.assertEqual(sum(r['dispatch']['passed'] for r in rows if r['site'].startswith('S6')),160)
        self.assertEqual(sum(r['votes'].count(False) for r in rows if r.get('votes')),9)
