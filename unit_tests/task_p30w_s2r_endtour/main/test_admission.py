from s2r_endtour.admission import reserve
from unittest import TestCase
class Forecast(TestCase):
    def test_exact(self):
        self.assertTrue(reserve(443400,900000)['dispatch'])
        self.assertFalse(reserve(443600,900000)['dispatch'])
    def test_same_agent(self):
        self.assertFalse(reserve(492600,900000)['dispatch'])
        self.assertTrue(reserve(492600,1200000)['dispatch'])
        self.assertTrue(reserve(412200,900000)['dispatch'])
    def test_invalid(self):
        for home,limit in ((412200.0,900000),(True,900000),(0,900000),(412221,900000),(412200,900001),(910000,900000)):
            with self.assertRaises(ValueError):reserve(home,limit)
