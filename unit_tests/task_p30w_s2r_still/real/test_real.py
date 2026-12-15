import unittest
import numpy as np
from s2r_still import real_math as r


class Wheel(unittest.TestCase):
    def test_rr_sign_and_energy(self):
        v = np.eye(4)
        a = r.modes(v)
        np.testing.assert_array_equal(a[:,1], np.array([-1,1,-1,1])/4)
        np.testing.assert_array_equal(a[:,2], np.array([-1,-1,1,1])/4)
        np.testing.assert_array_equal(a.sum(axis=1), v[:,3])
        np.testing.assert_array_equal((a*a).sum(1), (v*v).mean(1))
        with self.assertRaises(ValueError):
            r.modes(v[:,:3])

    def test_no_fit_on_unsupported_signal(self):
        z = np.array([.5, -1., 3.])
        self.assertAlmostEqual(r.ratio(z, -2*z), -2.)
        with self.assertRaises(ValueError):
            r.ratio(0*z, z)

    def test_signed_products_and_exact_sum(self):
        e = np.array([[5., 5., 5., 1.], [10., 10., 10., 2.]])
        a = r.partition(e, np.array([.2,.4]), 2.)
        self.assertAlmostEqual(a['common'], 10.)
        self.assertLess(a['side_extra'], 0.)
        self.assertAlmostEqual(a['gyro_share'], 1.)
        self.assertAlmostEqual(sum(a.values()), 2.5)

    def test_blocks_split_gaps_and_keep_tail(self):
        t = np.arange(28)*20_000_000
        t[26:] += 20_000_000
        x = np.arange(56.).reshape(28,2)
        low, high = r.blocks(t, x)
        np.testing.assert_allclose(low[:,0], [24.]*25+[50.,53.,53.])
        np.testing.assert_allclose(low+high, x)
        self.assertAlmostEqual(np.sum(low*high), 0.)
        with self.assertRaises(ValueError):
            r.blocks(t[::-1], x)

    def test_long_turn_sign_gaps_and_twelve_seconds(self):
        t = np.arange(1301)*10_000_000
        y = np.arange(1301)*-.01
        value,i,j = r.span(t,y)
        self.assertAlmostEqual(value,-12.)
        self.assertEqual(j-i,1200)
        t[600:] += 1
        t[1000:] += 1
        self.assertAlmostEqual(r.span(t,y)[0], -5.99)
        y[250] = np.nan
        self.assertAlmostEqual(r.span(t,y)[0], -3.99)

    def test_wrapped_turn_and_clock_reset(self):
        t = np.arange(1001)*5_000_000
        t[800:] -= 5_000_000_000
        y = np.angle(np.exp(1j*np.arange(1001)*.01))
        self.assertAlmostEqual(r.span(t,y)[0],7.99)


class ExtraClock(unittest.TestCase):
    def test_opening_before_future(self):
        from s2r_still.real_extra import opening
        t = np.arange(-2100,501,2)*1_000_000+100000
        x = np.zeros((len(t),16,7))
        x[:,:,6] = (np.arange(len(t))%200)[:,None]
        x[:,:,0] = (t//20_000_000)[:,None]
        grid = opening(t,x,0)
        self.assertEqual(len(grid),301)
        self.assertEqual(grid[-1]-grid[0],6_000_000_000)
        x[t>=0] = np.nan
        np.testing.assert_array_equal(grid,opening(t,x,0))
        with self.assertRaises(ValueError):
            opening(t,x*0,0)
