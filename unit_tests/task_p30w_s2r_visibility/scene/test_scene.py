from s2r_visibility import scene_core as s
import unittest
def row(idx,a=None,b=None,flag=0,first=0):
    return dict(seq=idx,t0=(a if a!=None else idx*100)*10**6,t2=(b if b!=None else idx*100)*10**6,first=first,full=flag)
class Runs(unittest.TestCase):
    def test_isolated(self):
        self.assertEqual(s.silent([row(0),row(1),row(2,flag=2),row(3,first=2),row(4)]),[(0,1,100),(4,4,0)])
    def test_missing_seq(self):
        self.assertEqual(s.silent([row(0),row(2)]),[(0,0,0),(2,2,0)])
    def test_clock(self):
        self.assertEqual(s.silent([row(0),row(1,200,250),row(2,400,501)]),[(0,1,200),(2,2,0)])
    def test_ns(self):
        self.assertEqual(s.silent([row(i) for i in range(21)]),[(0,20,2000)])
    def test_time_reversed(self):
        self.assertEqual(s.silent([row(0),row(1,0,100)]),[(0,0,0),(1,1,0)])
    def test_full(self):
        self.assertEqual(s.silent([row(0,first=2),row(1)],early=False),[(0,1,100)])

class Flags(unittest.TestCase):
    def test_unresolved(self):
        case=dict(alarm=True,alarm_reasons=['unresolved_preexisting_warning'])
        actual=None
        try:actual=s.reason_mask(case)
        except ValueError:actual='unsupported'
        self.assertEqual(actual,8)
    def test_foreign(self):
        with self.assertRaises(ValueError):
            s.reason_mask(dict(alarm=True,alarm_reasons=['other']))
    def test_disagree(self):
        with self.assertRaises(ValueError):
            s.reason_mask(dict(alarm=False,alarm_reasons=['obstacle']))
    def test_mix(self):
        self.assertEqual(s.reason_mask(dict(alarm=True,alarm_reasons=['uncertain_person','near_person','obstacle'])),7)

class Matching(unittest.TestCase):
    def test_wrap(self):self.assertEqual(s.nearest({1:179,2:5,3:30},-179),1)
    def test_opposite(self):self.assertEqual(s.nearest({1:0,2:210},178,180),1)
    def test_no_lookahead(self):self.assertFalse(s.eligible((10,0),(10,1)))
    def test_seam(self):self.assertTrue(s.eligible((178,1),(-177,1)))
    def test_phase(self):self.assertFalse(s.eligible((178,1),(-176.99,1)))
    def test_stable_ties(self):self.assertEqual(s.nearest({2:-1,1:1},0),1)
