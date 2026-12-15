import unittest

import edge_audit as audit


def trace(t, **changes):
    data = dict(status='estimated', channel='dq', command_effort_change_nm_at_baseline=1.,
                delay_ms=t, interval_ms=[t-2, t])
    return {**data, **changes}


class CheckEdge(unittest.TestCase):
    def test_sample_is_not_interval(self):
        self.assertEqual(audit.compare('FL_hip_joint', trace(6), trace(2)), dict(
            reason='paired', delta_ms=-4., lo_ms=-6., hi_ms=-2., point_4ms=True, interval_4ms=False))

    def test_exclusions(self):
        for label, patch in [('already_fallen', dict(status='already_fallen')),
                             ('different_sign', dict(command_effort_change_nm_at_baseline=-1)),
                             ('different_signal', dict(channel='q'))]:
            self.assertEqual(audit.compare('FL_hip_joint', trace(6), trace(2, **patch))['reason'], label)
        q = trace(6, channel='q')
        self.assertEqual(audit.compare('FL_foot_joint', q, q)['reason'], 'wheel_position_unusable')

    def test_native_board_time(self):
        import numpy as np
        t = np.arange(0, 26_000_000, 2_000_000, dtype=np.int64)
        row = trace(6, first_feedback_ns=10_000_000, confirmation_ns=14_000_000)
        audit.verify(t, 4_000_000, row)
        for invalid in (t[:-10], np.append(t, t[0]), t + 1):
            with self.assertRaises(ValueError):
                audit.verify(invalid, 4_000_000, row)
        with self.assertRaises(ValueError):
            audit.verify(t, 4_000_001, row)

    def test_duplicate_reset_preserves_real_right_turn(self):
        import csv
        import tempfile
        from pathlib import Path
        report = audit.Audit()
        report.names = ['FR_foot_joint']
        row = dict(axis=report.names[0], command_ns=123, capture='fake', real_status='estimated',
                   real_delay_ms=6.258875, action='手动holdout_CW', profile='factory',
                   reason='already_fallen')
        report.rows = [dict(row, test=mode) for mode in ('连续', '右转重置')]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'tables'
            report.export(out)
            with (out/'逐轴.csv').open(encoding='utf-8-sig') as stream:
                result = next(csv.DictReader(stream))
            self.assertEqual(result['real'], '1')
            self.assertEqual(result['手动轮驱_ms'], '6.258875')

    def test_hardware_mismatch(self):
        with self.assertRaises(ValueError):
            audit.Audit().bind(dict(device='P30'), None, None)
