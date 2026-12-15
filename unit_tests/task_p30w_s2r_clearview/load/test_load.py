import unittest
import numpy as np
from s2r_clearview import load_math as lm

class InverseTest(unittest.TestCase):
    def test_spatial_axes(self):
        matrices = np.tile([[1, 2, 0], [0, -1, 1], [1, 0, -1]], (4, 1, 1))
        forces = np.array([[1, 2, 40], [-3, 1, 10], [1, 0, 20], [3, -1, 30]])
        rhs = (matrices @ forces[..., None])[..., 0].T.ravel()
        np.testing.assert_allclose(lm.vertical(matrices, rhs), forces[:, 2])

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            lm.vertical(np.zeros((4, 3, 3)), np.ones(12))

    def test_estimates_not_truncated(self):
        load = np.array([[30., -10., 10., 20.]])
        np.testing.assert_allclose(lm.shares(load), [[60, -20, 20, 40]])
        for bad in [np.zeros((1, 4)), np.array([[1., 2., np.nan, 1.]])]:
            with self.assertRaises(ValueError):
                lm.shares(bad)

    def test_centered_acceleration(self):
        t = np.arange(15) * 2_000_000
        vel = np.arange(15)[:, None] * np.array([.012, -.002])
        np.testing.assert_allclose(lm.acceleration(t, vel), np.tile([6., -1.], (5, 1)))
        with self.assertRaises(ValueError):
            lm.acceleration(t * 3, vel)

    def test_no_future_no_wrap(self):
        t = np.array([5_000_001, 6_499_999])
        np.testing.assert_array_equal(lm.align(t, 5_000_000, 3), [0, 2])
        for bad in (t + 1, t - 2, np.repeat(t[0], 2)):
            with self.assertRaises(ValueError):
                lm.align(bad, 5_000_000, 3)


class WindowTest(unittest.TestCase):
    def test_axes_and_times(self):
        from s2r_clearview import load_run as rr
        x = rr.percentages(np.array([[40., 10., 20., 30.]]))
        np.testing.assert_allclose(x, [[40., 10., 20., 30., 70., 60.]])

    @staticmethod
    def trial(name, shift):
        from s2r_clearview import load_run as rr
        t = np.array([-300, -100, 0, 100]) * 1_000_000
        m = np.tile([25., 25., 25., 25.], (4, 1))
        x = m + np.array([shift, -shift, 0., 0.])
        loads = {n: m for n in ('contact', 'real_static', 'real_angular', 'real_edge', 'real_mit')}
        loads.update({n: x for n in ('sim_static', 'sim_angular', 'sim_edge')})
        stream = dict(name=name, t=t, at=0, loads=loads, axes=list(range(16)),
                      feedback=np.ones((4, 16, 5)), rate=np.ones(4), sim_rate=np.zeros(4))
        a, b, c = [], [], []
        rr.aggregate(stream, a, b, c)
        return a, b, c

    def test_windows_no_overlap(self):
        a, b, c = self.trial('CL2', 5)
        self.assertEqual((len(a), len(b), len(c)), (32, 64, 4))
        self.assertEqual([r['n'] for r in c], [1] * 4)
        self.assertEqual([r['diag_bias'] for r in c], [5.] * 4)

    def test_fixed_calibration_no_reuse(self):
        from s2r_clearview import load_run as rr
        rows = self.trial('CL2', 5)[2] + self.trial('D1L', -10)[2]
        result = rr.crosscheck(rows)
        self.assertEqual(result['C_diagonal_offset_pp'], 5)
        self.assertEqual(result['C']['diag_adjusted_pp'], 0)
        self.assertEqual(result['D']['diag_adjusted_pp'], 15)
