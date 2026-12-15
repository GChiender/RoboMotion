import unittest
import numpy as np
from s2r_reentry import support_math as m


class SupportPhase(unittest.TestCase):
    def test_anchor_ends_at_switch(self):
        t = np.array([-400., -300., -150., 0., 200.])
        np.testing.assert_allclose(m.shift(t, 90, True), [-310., -210., -105., 0., 200.])

    def test_strictly_monotone(self):
        t = np.arange(-1100., 401., 2.)
        for lag in (-240, 240):
            self.assertTrue(np.all(np.diff(m.shift(t, lag, True)) > 0))
        with self.assertRaises(ValueError):
            m.shift(t, 300, True)

    def test_equal_time_and_boundaries(self):
        t = np.arange(-3., 4.)
        y = np.column_stack((t, -t))
        np.testing.assert_array_equal(m.sample(t, y, t), y)
        np.testing.assert_allclose(m.sample(t, y, np.array([-.5, .25])), [[-.5,.5],[.25,-.25]])
        for query in (t+1, t-1, t[::-1]):
            with self.assertRaises(ValueError):
                m.sample(t, y, query)

    def test_reject_d_in_fit(self):
        bad = [dict(event=n) for n in ('CL2','CL3','CR1','D1L')]
        with self.assertRaisesRegex(ValueError, 'C only'):
            m.select(bad)

    def test_no_phase_on_flat_trace(self):
        t = np.arange(0.,1000.,2.)
        result = m.phase(t, t*0, np.sin(t))
        self.assertFalse(result['reliable'])
        self.assertIsNone(result['lag_ms'])

    def test_phase_lead_sign(self):
        t = np.arange(0.,1000.,2.)
        x = 2*np.pi*m.FREQUENCY*(t/1000.)
        result = m.phase(t, 2*np.cos(x), 3*np.cos(x+.4*np.pi))
        self.assertAlmostEqual(result['phase_cycles'], .2)
        self.assertAlmostEqual(result['lag_ms'], -200./m.FREQUENCY)

    def test_fixed_offset_recovery(self):
        t = np.arange(-2100.,950.,2.)
        y = np.tile(t[:,None], (1,6))
        events = [dict(event=n, t=t, sim_t=t, real=y+24, sim=y) for n in m.DEV]
        choices, folds, scores = m.select(events)
        self.assertEqual(choices['shift'], 24)
        self.assertEqual(choices['small'], 4)
        self.assertEqual(choices['gyro'], 24)
        self.assertEqual(set(folds['early'].values()), {24})
        self.assertEqual(sum(row['selected'] for row in scores), 6)

    def test_energy_projection_excludes_constant(self):
        t = np.arange(-1000.,0.,2.)
        oscillation = np.cos(t*2*np.pi*m.FREQUENCY/1000.)
        matrix = np.column_stack((oscillation-oscillation.mean(), np.ones_like(t)))
        harmonic, total = m.projected_energy(t, matrix)
        np.testing.assert_allclose(harmonic/total, [1.,0.], atol=1e-12)

    def test_no_post_switch_shift_for_anchor(self):
        times = np.arange(-20., 21., 2.)
        event={'sim_t':times-.1, 't':times}
        for lag in (-240, 240):
            query = m.query(event, times >= 0, lag, True)
            np.testing.assert_array_equal(query, event['sim_t'][times >= 0])
