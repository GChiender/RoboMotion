import unittest
from s2r_reserve.budget import allowance

class Serial(unittest.TestCase):
    def test_one_period(self):
        self.assertEqual(allowance([0,100000000],[60000000,70000000],[1000,2000]),60000000-1000)

    def test_backlog(self):
        # 160 ms in service leaves 60 ms already queued for pair 2.
        self.assertEqual(allowance([0,100000000],[160000000,50000000],[0,0]),20000000)
        self.assertEqual(allowance([0,100000000],[170000000,80000000],[0,0]),-20000000)

    def test_input(self):
        for bad in ([1,1],[2,1],[1]):
            with self.assertRaises(ValueError):allowance(bad,[1,2],[0,0])
