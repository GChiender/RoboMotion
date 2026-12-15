import unittest
from s2r_coasting.clock import Lease

M=1_000_000
S=20*M


def pair(i,t,age=130):
    return i,t,t-age*M,t+(250-age)*M,True,False


class TestLease(unittest.TestCase):
    def test_distinct_receipt(self):
        g=Lease()
        self.assertEqual(g.sample(0,[pair(0,0)]),1)
        self.assertEqual(g.sample(S,[]),2)
        self.assertEqual(g.sample(2*S,[]),2)
        self.assertEqual(g.sample(3*S,[pair(1,3*S)]),1)
        self.assertEqual(g.receipts,2)
        self.assertEqual(g.joins,1)

    def test_budget(self):
        g=Lease()
        self.assertEqual(g.sample(0,[pair(0,0,210)]),1)
        self.assertEqual(g.sample(S,[]),2)
        self.assertEqual(g.sample(2*S,[]),0)
        self.assertEqual(g.sample(3*S,[pair(1,3*S)]),0)

    def test_fault_and_alarm_priority(self):
        for kw in [dict(alarm=True),dict(fault=True),dict(proof=None),dict(connected=False)]:
            g=Lease()
            self.assertEqual(g.sample(0,[pair(0,0)]),1)
            self.assertEqual(g.sample(S,[pair(1,S)],**kw),0)
            self.assertEqual(g.sample(2*S,[pair(2,2*S)]),0)

    def test_replay(self):
        g=Lease()
        self.assertEqual(g.sample(0,[pair(0,0)]),1)
        self.assertEqual(g.sample(S,[pair(0,0)]),0)

    def test_clock_reversals(self):
        g=Lease()
        with self.assertRaises(ValueError):g.sample(0,[pair(0,1)])
        g=Lease()
        g.sample(0,[])
        with self.assertRaises(ValueError):g.sample(0,[])

    def test_counterfactual_epoch(self):
        g=Lease()
        self.assertEqual(g.sample(0,[pair(0,0)]),1)
        self.assertEqual(g.sample(S,[],alarm=True),0)
        self.assertEqual(g.sample(2*S,[pair(1,2*S)],new_trial=True),1)

from s2r_coasting.clock_compare import targets
from s2r_coasting.clock_stream import evaluate,synthetic,adapter
import numpy as np


class TestIsolation(unittest.TestCase):
    def test_future_not_read(self):
        frames=[pair(i,100*i*M) for i in range(4)]
        first=evaluate(0,350*M,(frames,[],[]))
        other=evaluate(0,350*M,(frames,[250*M],[]))
        np.testing.assert_array_equal(first['local'][:250],other['local'][:250])
        self.assertEqual(other['local'][250],0)
        np.testing.assert_array_equal(first['blank'],other['blank'])

    def test_edge_alignment(self):
        a=np.array([[0,1,0,0],[20*M,2,1,0],[40*M,3,1,0],[60*M,4,0,0]])
        known,flags,_,_,bracket=targets(np.array([0,M,20*M,41*M]),[a,a])
        self.assertEqual(list(known),[True,True,True,False])
        self.assertEqual(list(flags[:3]),[0,4,1])
        self.assertEqual(list(bracket),[False,False,True,False])

    def test_ideal_limit(self):
        rows=synthetic()
        active=lambda age:sum(r['active_before_fault'] for r in rows if r['case']=='normal' and r['age_ms']==age)
        self.assertEqual([active(k) for k in (130,131,132,150,230,231)],[20,20,19,1,0,0])

    def test_diagnostic_graph(self):
        result=evaluate(0,100*M,([pair(0,0,210)],[],[]))
        rows=adapter('example',result)
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]['base'],rows[0]['local']),('REVIEW','RUNNING'))
