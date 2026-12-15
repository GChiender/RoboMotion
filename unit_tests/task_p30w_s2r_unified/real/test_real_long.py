import unittest
from s2r_unified.real_long import extended


class Long(unittest.TestCase):
    def test_four(self):
        seq = 'ABCDABC'
        self.assertEqual([extended(seq[:n]) for n in range(1,8)], [0]*6+[4])

    def test_seven(self):
        seq = 'ABCDEFGABC'
        self.assertEqual([extended(seq[:n]) for n in range(1,11)], [0]*9+[7])

    def test_all(self):
        for p in range(4,9):
            self.assertEqual(extended(tuple(range(p))+(0,1,2)), p)

    def test_no_period(self):
        self.assertEqual(extended('ABCDEFGABX'), 0)

    def test_too_long(self):
        self.assertEqual(extended('ABCDEFGHIABC'), 0)

    def test_suffix(self):
        self.assertEqual(extended('xxxxxabcdabc'), 4)

    def test_priority(self):
        self.assertEqual(extended('ABABABABABAB'), 2)

    def test_not_full_period(self):
        self.assertEqual(extended('ABCDABCXABC'), 4)

    def test_gap(self):
        from s2r_unified.real_long import Streams
        monitor=Streams()
        for i in range(7):
            result=monitor.update(i,(i,i+int(i>=4)*150_000_000),(i,i%4))
        self.assertEqual(result,(0,0))

    def test_front_only(self):
        from s2r_unified.real_long import Streams
        monitor=Streams()
        for i in range(10):
            result=monitor.update(i,(i,i),(i%7,i))
        self.assertEqual(result,(7,0))

    def test_sequence(self):
        from s2r_unified.real_long import Streams
        monitor=Streams()
        for i in range(10):
            result=monitor.update(i+int(i>=6),(i,i),(i%7,i))
        self.assertEqual(result,(0,0))

    def test_injections(self):
        from s2r_unified.real_long_run import patterns
        plan=patterns(50000)
        self.assertEqual(plan['q7'][:7],(70,85,95,80,92,75,88))
        self.assertEqual(len(set(plan['distinct'])),20)
        self.assertEqual(plan,patterns(50000))
        self.assertNotEqual(plan['vary'],patterns(50021)['vary'])
        for mode,seq in plan.items():
            self.assertEqual(len(seq),20)
        for mode,at in [('q4',7),('q7',10),('distinct',None)]:
            seq=plan[mode]
            self.assertEqual(next((i for i in range(1,21) if extended(seq[:i])),None),at)
