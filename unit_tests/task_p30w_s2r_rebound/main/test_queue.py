"""Offline queue and matched arm regression."""
import unittest
from s2r_rebound import agent
class Queue(unittest.TestCase):
    def test_unknown(self):
        with self.assertRaises(ValueError):agent.pick('../../wrong','all')
    def test_missing_arm(self):
        with self.assertRaises(ValueError):agent.pick('P101','bad')
    def test_panel(self):
        p=agent.pick('all','all')
        self.assertEqual(len(p),120)
        self.assertEqual(len({r[-1][0]['family'] for r in p}),30)
        self.assertEqual(len({r[:2] for r in p}),120)
    def test_pressure(self):
        p=agent.pick('auto','all')
        self.assertEqual({x[0] for x in p},{'P114'})
        self.assertEqual([r[2] for r in p],['jitter','drift','drift','blind'])
    def test_bias(self):
        for arm in ['lost','light']:
            v=agent.pick('all',arm)
            self.assertEqual(sum(r[3]>0 for r in v),15)
            self.assertEqual(sum(r[3]<0 for r in v),15)
