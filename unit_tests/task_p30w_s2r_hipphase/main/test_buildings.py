import unittest
from s2r_hipphase.buildings import room
from s2r_endtour.atlas import goals,clearance
class TestRooms(unittest.TestCase):
    def test_footprint(self):
        sizes=set()
        for i in range(34):
            name,s=room(i)
            sizes.add(tuple(s['size']))
            self.assertTrue(all(clearance(s,g)>=.80 for g in goals(s)))
        self.assertEqual(len(sizes),34)
    def test_limit(self):
        for i in (-1,34):
            with self.assertRaises(ValueError):room(i)
    def test_distinct(self):
        self.assertGreaterEqual(len(set(room(i)[0] for i in range(34))),6)
    def test_replicable(self):
        self.assertEqual(room(27),room(27))
