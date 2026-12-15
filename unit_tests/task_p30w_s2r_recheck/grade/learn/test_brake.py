import unittest

class Caps(unittest.TestCase):
    def test_bound(self):
        from s2r_recheck.grade_brake import limit
        self.assertEqual(limit([.196,.025,-.2],175),[.175,.025,-.2])
        for u in ([0,0,.42],[0,0,0],[.15,.10,.2],[-.16,0,0]):
            self.assertEqual(limit(u,185),u)
        with self.assertRaises(ValueError):limit([.2,0,0],220)

    def test_priority(self):
        from s2r_recheck.grade_brake import rank
        def r(speed,strict,excited,late):
            return dict(speed=speed,strict=strict,stimulus=excited,late=late,complete=2,accepted=30)
        a,b,c,d=r(195,3,4,1),r(175,3,4,0),r(185,4,3,0),r(195,1,4,0)
        self.assertIs(max((a,b,c,d),key=rank),b)

class Exposure(unittest.TestCase):
    def test_no_avoidance(self):
        from s2r_recheck.grade_brake_check import verdict
        base=dict(trigger_ms=600,stimulus=1,strict=1,late=0,reason='measured')
        self.assertEqual(verdict(base),'通过')
        self.assertIn('未触发',verdict(dict(base,trigger_ms=None,stimulus=0,strict=0)))
        self.assertIn('非首段',verdict(dict(base,trigger_ms=22000,stimulus=0,strict=0)))
        self.assertIn('超时',verdict(dict(base,late=1,strict=0)))
        self.assertIn('途中',verdict(dict(base,late=1,strict=0,reason='not_stopped_in_route')))

class Matched(unittest.TestCase):
    def test_time(self):
        from s2r_recheck.grade_brake_pairs import at
        import numpy as np
        q=np.array([[1.,.25],[2.,.4],[3.,.5]])
        self.assertEqual(list(at(q,40)),[2.,.4])
        with self.assertRaises(ValueError):at(q,0)
        with self.assertRaises(ValueError):at(q,41)
