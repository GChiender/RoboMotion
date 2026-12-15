import unittest
from s2r_reserve.fast_core import queue,same


class Times(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(queue([100000000,150000000],[0,50000000],[1,2],[80000000,15000000]),
                         [(180000000,0,69999999,None),(195000000,30000000,104999998,54999999)])
    def test_exact(self):
        self.assertEqual(queue([100000000,200000000],[0,100000000],[0,0],[50000000]*2)[1][-1],0)
    def test_uncertainty(self):
        self.assertEqual(queue([100000000,200000000],[0,100000000],[1,0],[50000000]*2)[1][-1],-1)
    def test_bad_clock(self):
        for args in [([1],[2],[0],[2]),([1],[0],[0],[0]),([1,2],[0],[0],[2])]:
            with self.assertRaises(ValueError):queue(*args)
    def test_alarm_not_enough(self):
        a=dict(alarm=True,people=1)
        self.assertFalse(same(a,dict(a,people=2)))
        self.assertTrue(same(a,dict(a)))
        self.assertFalse(same(a,dict(a,alarm=1)))


class Margins(unittest.TestCase):
    def test_constant_nominal_limits(self):
        import numpy as np
        from s2r_reserve.fast_measure import coverage,MS
        ts=np.arange(4)*100*MS
        for duration,adjacent,reserve in ((30,3,3),(50,3,0),(51,0,0)):
            rx=ts+100*MS
            q=coverage(ts,ts*0,rx,rx+duration*MS)
            self.assertEqual((q['bridged'],q['spare20'],q['single']),(adjacent,reserve,4))

    def test_order(self):
        import numpy as np
        from s2r_reserve.fast_measure import coverage
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            coverage(*[np.zeros(2,dtype=int)]*4)

class Independent(unittest.TestCase):
    def test_fifo(self):
        import numpy as np
        from s2r_reserve.fast_check import fifo
        self.assertEqual(fifo(np.array([4,8,14,30]), np.array([8,10,6,2])).tolist(),[12,22,28,32])
