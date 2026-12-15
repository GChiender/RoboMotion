import unittest
from s2r_gapstudy.isolate import select


NAMES=tuple(f'{leg}_{kind}_joint' for kind in ('hip','thigh','calf','foot') for leg in ('FL','FR','RL','RR'))

class AxisSelection(unittest.TestCase):
    def test_left_front(self):
        self.assertEqual(select(NAMES,('FL',)),(0,4,8))

    def test_hips(self):
        self.assertEqual(select(NAMES,('hip',)),(0,1,2,3))

    def test_pair(self):
        self.assertEqual(select(NAMES,('RL','FR')),(1,2,5,6,9,10))

    def test_single(self):
        self.assertEqual(select(NAMES,('RR_thigh_joint',)),(7,))

    def test_wrong_order(self):
        with self.assertRaises(ValueError):
            select(NAMES[::-1],('FL',))

    def test_repeated(self):
        with self.assertRaises(ValueError):
            select(NAMES,('RL','RL'))

    def test_mixed(self):
        with self.assertRaises(ValueError):
            select(NAMES,('RL','thigh'))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            select(NAMES,('FL_foot_joint',))

    def test_non_empty(self):
        with self.assertRaises(ValueError):
            select(NAMES,())

    def test_keep_wheels_and_unselected_legs(self):
        from s2r_gapstudy.isolate import replace
        import numpy as np
        a=np.zeros((2,16,6))
        b=np.ones_like(a)
        q=replace(a,b,(1,5,9))
        self.assertEqual(q.sum(),36)
        self.assertTrue(q[:,[1,5,9]].all())
        self.assertEqual(a.sum(),0)
        self.assertTrue(b.all())

    def test_refuse_wheel(self):
        from s2r_gapstudy.isolate import replace
        import numpy as np
        a=np.zeros((2,16,6))
        with self.assertRaises(ValueError):
            replace(a,a,(12,))

    def test_full_roster(self):
        from s2r_gapstudy.isolate import roster
        rows=list(roster(NAMES))
        self.assertEqual(len(rows),34)
        self.assertEqual(len({indices for _,indices in rows}),34)

    def test_same_leg_pairs(self):
        from s2r_gapstudy.isolate import pairs
        rows=list(pairs(NAMES))
        self.assertEqual(len(rows),12)
        self.assertEqual(len({v for k,v in rows}),12)
        self.assertIn(('RR:hip+thigh',(3,7)),rows)
        self.assertIn(('FL:thigh+calf',(4,8)),rows)
