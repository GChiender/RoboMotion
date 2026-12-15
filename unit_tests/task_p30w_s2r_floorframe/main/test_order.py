from unittest.mock import patch
import unittest
from s2r_floorframe import agent
class Route(unittest.TestCase):
    def setUp(self):
        src=[(dict(site=site,case=mode),None) for site in ['P1','P9'] for mode in agent.CASES]
        p=patch.object(agent,'tasks',return_value=src)
        self.addCleanup(p.stop);p.start()
    def test_one(self):
        self.assertEqual(len(agent.select('P9','low')),1)
    def test_all(self):
        self.assertEqual(len(agent.select('all','all')),12)
    def test_offline(self):
        for site in ['live','P0','..']:
            with self.assertRaises(ValueError):agent.select(site,'clear')
    def test_auto(self):
        with patch.object(agent,'read',return_value=[dict(site='P1',world_ms='40',peak_mm='30'),dict(site='P9',world_ms='120',peak_mm='20')]):
            self.assertEqual(agent.select('auto','all')[0][0]['site'],'P9')
