import unittest
import p30_pair as p

class TestRight(unittest.TestCase):
    def test_right_start_disjoint_commands_and_pre_roll(self):
        d=p.load()
        for i in (0,1):
            pair=p.cut(d,i)
            w=p.cut(d,i,right_only=True)
            self.assertEqual(w['gates'].tolist(),pair['gates'][1:].tolist())
            self.assertGreater(w['t0'],pair['gates'][0,1])
            self.assertLessEqual(w['t0'],pair['gates'][1,0]-200*p.MS)
            self.assertEqual(pair['t1'],w['t1'])
