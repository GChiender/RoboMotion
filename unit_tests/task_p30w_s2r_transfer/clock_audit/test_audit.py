import unittest

class Clock(unittest.TestCase):
    def test_reads(self):
        from verify import reads
        self.assertEqual(reads(3, 1, 7), (2, 0))
        self.assertEqual(reads(3, 4, 10), (0, 0))
        self.assertEqual(reads(43, 1, 7), (42, 36))
        self.assertEqual(reads(43, 4, 10), (39, 33))
        self.assertEqual(reads(63, 4, 10), (59, 53))

    def test_apply(self):
        from verify import source
        self.assertEqual(source(2, 0), -1)
        self.assertEqual(source(3, 0), 0)
        self.assertEqual(source(10, 8), -1)
        self.assertEqual(source(11, 8), 0)
        self.assertEqual(source(14, 12), -1)
        self.assertEqual(source(15, 12), 0)
        self.assertEqual(source(34, 12), 0)
        self.assertEqual(source(35, 12), 1)

    def test_alias_interval(self):
        from verify import alias_interval
        from numpy import array
        lower, upper = alias_interval(array([1, 21]), array([2,4,6,8,10,22,24,27,29]))
        self.assertEqual((lower,upper),(6,7))
