import unittest
from s2r_continuum.runclock import local,MS,require_still
from s2r_headstart import trial

class Epoch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=list(trial.schedule('ahead').values())
    def test_last_and_first(self):
        warm,stream=local(self.rows,412200)
        self.assertEqual(tuple(warm)[-1:],(-40,))
        self.assertEqual(warm[-40],(6,-61026000,-51836000,-15654959,65512376,2334))
        self.assertEqual(stream[20],(7,6956000,16131000,48354541,135260966,2042))
        self.assertEqual(len(warm),47)
        self.assertEqual(len(stream),1864)
    def test_fail_if_exhausted(self):
        with self.assertRaises(ValueError):local(self.rows,540000)
    def test_keep_deadline(self):
        with self.assertRaises(ValueError):require_still(300_000_000,531_000_000)
        self.assertIsNone(require_still(300_000_000,530_000_000))
