from s2r_rgb import circuit as t
import unittest
class Plan(unittest.TestCase):
    def test_full(self):
        self.assertTrue(callable(t.jobs))
        result=t.jobs()
        self.assertEqual(len(result),24)
        self.assertEqual(len({(s['family'],v) for s,v in result}),24)
        self.assertEqual({s['id'] for s,v in result},{f'P{i}' for i in range(31,37)})
    def test_claim(self):
        self.assertTrue(callable(t.check))
        r=dict(passed=True,accepted=1,receipts=1,actions=1,complete=True,checks=3,stop_ms=1500,
                resume_after_clear_ms=2000,collision=None,trip_ms=None,min_person_gap_m=.1,
                max_angle=2,max_position=.04)
        self.assertTrue(t.check(r))
        for d in [dict(resume_after_clear_ms=1999),dict(stop_ms=2201),dict(trip_ms=0),
                  dict(accepted=0),dict(max_angle=5.1),dict(collision='wall')]:
            self.assertFalse(t.check(dict(r,**d)))
