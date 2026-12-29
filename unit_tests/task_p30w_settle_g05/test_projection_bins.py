"""Independent direct mass transport on a grid, no random draws or CDF recurrence."""

import math
import unittest
import numpy as np
from projection_law import review


def discretize(m):
    x = np.arange(-m, m + 1) / m
    t = np.arctanh((x[:-1] + x[1:]) * 0.5) / 0.2
    cdf = np.r_[0.0, [0.5 * math.erfc(-y / math.sqrt(2)) for y in t], 1.0]
    g = np.diff(cdf)
    p = np.zeros_like(x)
    p[m] = 1.0
    n = m // 4
    out = []
    for _ in range(18):
        # Each final bin can receive the exact proposal or either limiting move.
        q = np.pad(p, n)
        h = np.cumsum(np.r_[0.0, q])
        follow = g * (h[2 * n + 1 :] - h[: -2 * n - 1])
        clipped = q[: -2 * n] * (1 - cdf[1:]) + q[2 * n :] * cdf[:-1]
        p = follow + clipped
        out.append(
            (p.sum(), clipped.sum(), p[abs(x) > 0.25].sum(), math.sqrt(p @ (x * x)))
        )
    return np.array(out)


class Distribution(unittest.TestCase):
    def test_refinement(self):
        reference = np.array(
            [
                (1.0, row["slew"], row["reset_above"], row["normalized_rms"])
                for row in review()
            ]
        )
        errors = []
        for m in (2048, 8192, 32768):
            actual = discretize(m)
            np.testing.assert_allclose(actual[:, 0], 1, rtol=0, atol=1e-12)
            errors.append(abs(actual - reference).max())
        self.assertLess(errors[-1], 0.00005)
        self.assertLess(errors[1], errors[0] / 3.0)
        self.assertLess(errors[2], errors[1] / 3.0)
