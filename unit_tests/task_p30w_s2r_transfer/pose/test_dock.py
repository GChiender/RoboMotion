import math
import unittest

import numpy as np
from s2r_transfer.pose import offset
from s2r_transfer.pose_dock import align


class Align(unittest.TestCase):
    def test_known_start(self):
        start = [1.4,1.8]
        p = np.array([*start,.6,1.,0.,0.,0.])
        first = offset(p,-.02,.06,1.7)
        correction = align(start,first)
        np.testing.assert_allclose(correction(first),p,atol=1e-12)
        future = offset(p,.8,.7,179.7)
        observed = offset(future,-.02,.06,1.7)
        np.testing.assert_allclose(correction(observed),future,atol=1e-12)

    def test_preserve_delay(self):
        q = np.array([1.,1.,.6,1.,0.,0.,0.])
        fix = align([1.,1.],q)
        np.testing.assert_allclose(fix(q),q,atol=1e-12)
