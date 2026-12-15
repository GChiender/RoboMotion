import unittest

import numpy as np
from s2r_transfer.pose_check import receipt


class Timing(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((30,45))
        self.p[:,3] = 1
        self.q = np.zeros((31,7))
        self.q[:,3] = 1
        self.r = dict(ms=500,index=0,pos=0.,ang=0.,velocity=0.,omega=0.,accepted=True)
        self.tasks = [[0,[0,0],0.,False]]

    def test_hidden_offset(self):
        self.p[24,0] = .081
        row = receipt(self.r,self.tasks,self.p,self.q)
        self.assertEqual(row['status'],'false_accept')
        self.assertAlmostEqual(row['true_mm'],81.)

    def test_previous_tick(self):
        self.p[25,0] = .081
        self.assertEqual(receipt(self.r,self.tasks,self.p,self.q)['status'],'valid')

    def test_invalid_feedback(self):
        self.q[25,0] = .021
        with self.assertRaises((AssertionError,ValueError)):
            receipt(self.r,self.tasks,self.p,self.q)


class Lap(unittest.TestCase):
    def test_single_false_accept_rejects_whole_lap(self):
        from s2r_transfer.pose_check import strict
        self.assertFalse(strict(True, ['valid','false_accept'],2))
        self.assertFalse(strict(True, ['valid'],2))
        self.assertFalse(strict(False, ['valid','valid'],2))
        self.assertTrue(strict(True, ['valid','valid'],2))
