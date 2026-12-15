import unittest
from s2r_reserve.onset import first_tick

class Onset(unittest.TestCase):
    def test_turn(self):
        self.assertEqual(first_tick([520,540,3000],440),520)
    def test_separate(self):
        self.assertEqual(first_tick([440,2980],440),440)
        for seq in ([],[420,2980],[440,460],[2980],[440,1600,4500],[460,440,2980]):
            with self.assertRaises(ValueError):first_tick(seq,440)
