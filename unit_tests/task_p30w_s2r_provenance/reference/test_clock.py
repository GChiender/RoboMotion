import unittest
from s2r_provenance.reference_clock import Clock
class Clocks(unittest.TestCase):
    def setUp(self):
        self.a=[(10,102,108,112),(110,202,208,211)]
    def test_known_at(self):
        clock=Clock(self.a,50)
        with self.assertRaisesRegex(ValueError,'clock_missing'):clock.project(120,210)
    def test_causal(self):
        x=Clock(self.a+[(1000,1098,1110,1111)],100)
        self.assertEqual(x.project(110,211),(205,3))
        self.assertEqual(x.project(111,211),(206,4))
    def test_ppm(self):
        self.assertEqual(Clock(self.a,50).project(1000110,1100000),(1000205,53))
    def test_impossible(self):
        with self.assertRaisesRegex(ValueError,'clock_conflict'):
            Clock(self.a+[(1010,1200,1204,1204)],50)
    def test_gap(self):
        with self.assertRaisesRegex(ValueError,'clock_gap'):
            Clock(self.a,50).project(3_000_000_000,3_100_000_000)
    def test_epoch(self):
        with self.assertRaisesRegex(ValueError,'clock_order'):
            Clock(self.a+[(50,300,302,304)],50)
    def test_zero(self):
        with self.assertRaisesRegex(ValueError,'clock_contract'):
            Clock(self.a,-1)
    def test_late_known(self):
        clock=Clock(self.a+[(1110,1202,1208,1700)],50)
        self.assertEqual(clock.project(1110,1500),(1205,4))
