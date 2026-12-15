import unittest
from s2r_handoff import stand_edge as e

class TestEdge(unittest.TestCase):
    def test_jobs(self):
        self.assertEqual(len(e.jobs()),12)
        self.assertEqual(e.decode('Y035'),('SIDE',.035))
        self.assertEqual(e.decode('X050'),('DW',.05))
        for bogus in ('Y020','Z035','Y40'):
            with self.assertRaises(ValueError):e.decode(bogus)
