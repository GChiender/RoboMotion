from sustained_replay import identical
import unittest
import numpy as np


class Inclusive(unittest.TestCase):
    def test_one_endpoint_only(self):
        a = dict(pos=np.zeros((2, 3)), cmd=np.zeros((2, 3)))
        b = dict(pos=np.zeros((3, 3)), cmd=np.zeros((2, 3)))
        self.assertTrue(identical(a, b))
        for wrong in (
            a,
            dict(pos=np.zeros((3, 3))),
            dict(b, cmd=np.ones((2, 3))),
            dict(b, pos=np.ones((3, 3))),
        ):
            with self.assertRaises(ValueError):
                identical(a, wrong)
