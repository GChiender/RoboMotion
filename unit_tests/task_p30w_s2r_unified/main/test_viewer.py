from unittest import TestCase
from s2r_unified.atlas import classify

def case(profile, complete='1', identified='0', qualified='1'):
    return dict(profile=profile,complete=complete,identified=identified,qualified=qualified)

class DisplayTests(TestCase):
    def test_V1_missed_despite_return(self):
        self.assertEqual(classify(case('odd')),'miss')

    def test_V1_short_recovered(self):
        self.assertEqual(classify(case('clear')),'done')

    def test_V1_not_qualified(self):
        self.assertEqual(classify(case('clean',qualified='0')),'held')

    def test_V1_sensor(self):
        self.assertEqual(classify(case('missing','0','0','0')),'review')
        self.assertEqual(classify(case('native','0','0','0')),'review')
        self.assertEqual(classify(case('clean','0','0','0')),'unexpected')

    def test_V1_extension(self):
        self.assertEqual(classify(case('seven','0','1','0')),'caught')

from s2r_unified.atlas import last_seen
import numpy as np

class TimeTests(TestCase):
    def test_V2_no_future(self):
        np.testing.assert_array_equal(last_seen(np.array([100,200,320]),np.array([0,100,120,300,320])),[-1,0,0,1,2])

    def test_V2_clock(self):
        with self.assertRaises(ValueError):
            last_seen(np.array([100,200,200]),np.array([0]))
