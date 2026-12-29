import unittest
import numpy as np


class Chain(unittest.TestCase):
    def test_command_plus_plant(self):
        from phase_chain import harmonic, parts

        t = np.linspace(0, 4.08, 2000)
        y = 3 + 2 * np.cos(2 * np.pi * 2.15 * t[:, None] + np.deg2rad([173, -142]))
        az, amp, fit = harmonic(t, y, 2.15)
        np.testing.assert_allclose(az, [173, -142], atol=1e-8)
        np.testing.assert_allclose(amp, 2, atol=1e-8)
        np.testing.assert_allclose(fit, 1, atol=1e-10)
        # Measured and simulated reference differ by +30 degrees. Their
        # responses lag by 20 and 25 degrees. The relative lag must be -5.
        self.assertEqual(parts(162, -168, 142, 167), (30.0, 25.0, -5.0))
        self.assertEqual(parts(-170, 172, 177, 179), (-18.0, 2.0, 20.0))

    def test_no_cycle_and_bad_clock(self):
        from phase_chain import harmonic

        t = np.arange(100) * 0.004
        a, _, fit = harmonic(t, np.ones((100, 2)), 2.0)
        self.assertTrue(np.isnan(a).all())
        self.assertTrue((fit == 0).all())
        with self.assertRaises(ValueError):
            harmonic(t[::-1], np.ones((100, 2)), 2.0)

    def test_circular(self):
        from phase_chain import pool

        c = pool([178.0, -178.0])
        self.assertAlmostEqual(abs(c["mean"]), 180.0)
        self.assertGreater(c["R"], 0.99)
        self.assertEqual(c["mae"], 178.0)
        self.assertIsNone(pool([])["mean"])
