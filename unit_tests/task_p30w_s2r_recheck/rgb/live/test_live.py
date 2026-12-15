import unittest
from s2r_recheck.rgb_live import schedule,validate
class Live(unittest.TestCase):
    def test_order(self):
        self.assertEqual(schedule([[4,1],[6,7]],10),[(10,0,1),(13,0,0),(15,1,0),(16,1,1)])
    def test_barrier(self):
        validate('async',[1,8],[2,8],[3,9],[4,10],10,11,12,6)
        validate('serial',[1,8],[2,8],[9,10],[10,11],11,11,12,6)
        for mode,begin,end,gpu,early in [('serial',[3,9],[4,10],10,11),('async',[1,9],[4,10],10,11),
              ('async',[3,9],[4,10],9,11),('async',[3,9],[4,10],10,13)]:
            with self.assertRaises(ValueError):validate(mode,[1,8],[2,8],begin,end,gpu,early,12,6)
