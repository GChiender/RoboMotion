"""SR11 historical integration only. No device I/O."""
import unittest
import numpy as np

from turn_cases import load_case, predict, rolling, plant, score_mit, CASES


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=load_case(CASES[0])

    def test_inputs_and_causal_rows(self):
        c=self.c
        self.assertEqual(len(c['ticks']),1041)
        self.assertEqual(c['mode'].sum(),513)
        self.assertTrue(np.all(c['state_time']<c['ticks']))
        self.assertTrue(np.all(c['imu_time']<c['ticks']))
        self.assertEqual(c['state_time'].dtype,np.dtype('int64'))
        self.assertEqual(c['warm'],5)
        self.assertTrue(np.array_equal(c['ticks'][np.flatnonzero(c['mode'])[0]:][:2],
                                       c['t'][[1833,1843]]))
        self.assertFalse(c['reference']['metrics']['summary']['error_deg']>-30)

    def test_right_single_step(self):
        c=self.c
        one=predict(c,'one')
        score=score_mit(c,one)
        for phase in ['start','entry','drive','release','rest','all']:
            self.assertGreater(score[phase]['n'],0)
            self.assertLess(score[phase]['max_q'],1e-6)
            self.assertLess(score[phase]['max_wheel'],1e-5)
        self.assertEqual(score['all']['n'],len(c['ticks'])-c['warm'])
        self.assertGreater(score_mit(c,predict(c,'copy'))['entry']['max_q'],.02)
        self.assertGreater(score_mit(c,predict(c,'raw'))['drive']['max_q'],.02)
        self.assertEqual(one.shape,(len(c['ticks'])-c['warm'],16,6))

    def test_autoregressive_never_reads_future_commands(self):
        c=self.c
        current=predict(c,'recurrent')
        other=dict(c,actual=c['actual'].copy(),prior=c['prior'].copy())
        other['actual'][c['warm']:]=np.nan
        other['prior'][c['warm']:]=np.nan
        np.testing.assert_array_equal(current,predict(other,'recurrent'))

    def test_exact_plant_and_no_measurement_leak(self):
        c=self.c
        # Short prefix in this test. Full horizons run in the end-to-end check.
        card,bot=plant()
        end=c['ticks'][c['warm']+18]
        def once(x):
            controls,trace=rolling(x,card,bot,end)
            self.assertEqual(controls.shape,(19,16,6))
            self.assertEqual(trace['t_ns'][-1],end)
            self.assertGreater(abs(trace['dq']).max(),0)
            return trace['q']
        prefix=once(c)
        other=dict(c)
        for key in ['q','dq','gravity','omega','prior','actual']:
            other[key]=c[key].copy()
            other[key][c['warm']:]=np.nan
        np.testing.assert_array_equal(prefix,once(other))
