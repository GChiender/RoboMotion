import unittest
from s2r_continuum.endurance import portion,bind,comparison
from s2r_continuum.proof import FIELDS,FLAGS

class Continuity(unittest.TestCase):
    def test_clock_binding(self):
        b=[(7,1,5,8,14,2),(8,12,16,23,20000014,3)]
        self.assertEqual(bind(b,b),b)
        for change in [b[:1],b[::-1],[b[0],(*b[1][:4],21000000,3)]]:
            with self.assertRaises(ValueError):bind(change,b)

    def test_no_false_comparison(self):
        v=dict.fromkeys(FIELDS+FLAGS+['crops'],1)
        self.assertEqual(comparison(v,v),(0,0,0))
        self.assertEqual(comparison(v,dict(v,crops=2)),(0,0,1))
        self.assertEqual(comparison(v,None),(None,None,None))

    def test_metrics(self):
        x={'seq':10,'late':0,'phases_late':0,'slack_ns':2,'latency_ns':12,'alarm':None,
           'changes':None,'flags':None,'diff_crop':None,'early_crop':1,'crops':4}
        y=portion('x',[x,dict(x,seq=11,late=1,deadline_ns=7000000,alarm=5,phases_late=4,slack_ns=-2)])
        self.assertEqual([y[k] for k in ['pairs','compared','late','first_ms','slack','sensitive','phase_total','alarm95']],[2,0,1,7,-2,1,4,5])
        self.assertIsNone(y['changes'])
