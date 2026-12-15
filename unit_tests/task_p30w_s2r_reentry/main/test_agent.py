import unittest
from s2r_reentry import agent

class Offline(unittest.TestCase):
    def test_unique(self):
        jobs=[['forecast900','U801','avoid_left','forecast',0,.55,False]]
        self.assertEqual(agent.select(jobs,'U801','left','forecast900'),0)
        for items in ([],jobs*2):
            with self.assertRaises(ValueError):agent.select(items,'U801','left','forecast900')
    def test_direction(self):
        for side in ('left','left/..','../',''):
            with self.assertRaises(ValueError):
                agent.select([['forecast900','U801','avoid_right']],'U801',side,'forecast900')
    def test_selector(self):
        with self.assertRaises(ValueError):agent.single('U801','left','forecast900','../')
