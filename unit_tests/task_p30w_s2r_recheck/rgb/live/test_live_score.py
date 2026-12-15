import unittest
from s2r_recheck.rgb_live_score import stats,slide,validate_clocks
class Score(unittest.TestCase):
    def test_jitter(self):
        x={'base':100,'origin':1000,'due':[101,102]}
        self.assertEqual(slide(x,103),1003)
        validate_clocks(x,[{'host_ns':1001},{'host_ns':1002}])
        with self.assertRaises(ValueError):validate_clocks(x,[{'host_ns':1002},{'host_ns':1002}])
    def test_invalid(self):
        s=[dict(ready_ns=t*10**6,age_ns=200000000,invalid=(['age'] if t==5 else []),conversion_ns=1)
           for t in (0,5,10)]
        total,profiles=stats(s,0,100000000)
        self.assertEqual(len(profiles),20)
        self.assertEqual(profiles[0]['fresh_ticks'],2)
        self.assertEqual(total['continuous'],0)
