from unittest import TestCase
from s2r_rate.gpu_score import optimistic

class Stages(TestCase):
    def test_upper_bound_saving(self):
        self.assertEqual(optimistic(3,5,10,26,2),21)

    def test_primary_later(self):
        self.assertEqual(optimistic(11,5,15,19,1),15)

    def test_no_crop_unchanged(self):
        self.assertEqual(optimistic(11,5,15,19,0),19)

    def test_bad_clock(self):
        for record in [(0,1,1,2,0),(1,1,1,0,1),(2,3,1,3,0),(2,1,3,4,-1),(3,3,3,4,False)]:
            with self.subTest(record=record), self.assertRaises(ValueError):
                optimistic(*record)
