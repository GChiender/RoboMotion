from unittest import TestCase
from s2r_rebound.pair_sweep import action
class Clock(TestCase):
    def test_lagged_reference_detects(self):
        r=action(.18,2,0,'ok','stamp')
        self.assertEqual((r['hazard'],r['observed'],r['first_hold'],r['first_recovery']),(760,900,900,3900))
        self.assertEqual((r['over_ms'],r['known_over_ms']),(140,0))
    def test_old_pair(self):
        r=action(0,2,0,'ok','agreement')
        self.assertEqual((r['known_over_ms'],r['first_hold']),(900,None))
    def test_error_cancellation(self):
        r=action(-.4,2,0,'ok','receipt')
        self.assertTrue(r['holds'])
        r=action(-.18,2,0,'ok','receipt')
        self.assertGreater(r['known_over_ms'],0)
    def test_false_hold(self):
        self.assertEqual(action(.4,0,0,'ok','receipt')['first_hold'],100)
        self.assertIsNone(action(.4,0,0,'ok','stamp')['first_hold'])
    def test_expiry_and_return(self):
        r=action(-.18,0,0,'gap','stamp')
        self.assertEqual((r['first_hold'],r['first_recovery']),(20,3000))
    def test_persistent_outage(self):
        r=action(.4,2,0,'lost','stamp')
        self.assertIsNone(r['first_recovery'])
        self.assertEqual((r['first_hold'],r['expired_ms'],r['end_allow']),(20,0,0))
    def test_recovery_interrupt(self):
        r=action(.18,2,0,'tail','stamp')
        self.assertEqual(r['first_recovery'],4400)
    def test_exact_threshold(self):
        self.assertIsNone(action(.4,1.5,0,'ok','stamp')['first_hold'])
