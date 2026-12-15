import unittest

from s2r_jointpatrol import view


class Mission(unittest.TestCase):
    def test_timeout_is_not_success(self):
        self.assertEqual(view.classify(0, 0, 'hold_timeout'), '超时待核')

    def test_complete_but_not_passed(self):
        self.assertEqual(view.classify(0, 1, 'complete'), '完成未过')

    def test_invalid_pass(self):
        with self.assertRaises(ValueError):
            view.classify(1, 0, 'hold_timeout')

    def test_missing_alarm_station(self):
        self.assertEqual(view.alarm_result([], 2), '未到故障站')

    def test_rejection_requires_receipt(self):
        station = dict(expected='alarm', signed=None, reason='', n=1)
        self.assertEqual(view.alarm_result([station], 1), '未确认')
        station['reason'] = 'panel_unreadable'
        self.assertEqual(view.alarm_result([station], 1), '正确拒签')
        station.update(reason='', signed=400)
        self.assertEqual(view.alarm_result([station], 1), '故障误签')

    def test_wrong_ground_truth(self):
        with self.assertRaises(ValueError):
            view.alarm_result([dict(expected='normal', n=1)], 1)

    def test_trailing_activity(self):
        self.assertEqual(view.periods([False, True, True, False, True]), [[20, 60], [80, 100]])
        self.assertEqual(view.periods([]), [])

    def test_fixed_lead_penalizes_early_restart(self):
        self.assertEqual(view.margin([[0, 600], [1720, 1820]], 1210.5, 1800), -589.5)
        self.assertEqual(view.margin([[0, 600], [1800, 1820]], 1210.5, 1800), 610.5)

    def test_trace_clock_and_endpoint(self):
        import numpy as np
        import base64
        q = np.zeros((1043, 7))
        q[:, 3] = 1
        q[0, 0] = 1.234
        q[-1, :2] = [3.141, 1.009]
        payload = view.route(q)
        path = np.frombuffer(base64.b64decode(payload), '<i2').reshape(-1, 3)
        self.assertEqual(len(path), 1010)
        self.assertEqual(path[0, 0], 1234)
        self.assertEqual(list(path[-1]), [3141, 1009, 0])

    def test_path_validation(self):
        import numpy as np
        with self.assertRaises(ValueError):
            view.route(np.full((2, 7), np.nan))

    def test_malformed_html_content(self):
        self.assertNotIn('<', view.embed(dict(reason='</script>')))

    def test_hash_required(self):
        with self.assertRaises(ValueError):
            view.verify(b'image', 'wrong')

    def test_reject_duplicate_missions(self):
        rows = [dict(site='W101', batch='guard_test_red1')]*2
        with self.assertRaises(ValueError):
            view.roster(rows, 2)

    def test_case_coverage(self):
        self.assertEqual(view.batch_key('guard_once_late_forecast'), 'once')
        self.assertEqual(view.batch_key('guard_test_replay'), 'fault')
        with self.assertRaises(ValueError):
            view.batch_key('unknown')

    def test_outside_root(self):
        from pathlib import Path
        with self.assertRaises(ValueError):
            view.source(Path.cwd(), '../other/trace.npz')


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.check = dict(station=3, expected='normal', predicted='normal', action_id='x', ms=2000)
        self.log = [dict(kind='normal', action='x', step=7, ms=2000)]
        self.acks = [dict(accepted=True, ms=3400, id='x', index=7)]

    def test_read_not_acknowledged(self):
        s = view.witness(self.check, self.log, [], 'geometry_outside_arrival')
        self.assertIsNone(s['signed'])
        self.assertEqual(s['result'], '已读未签')

    def test_consumption_needs_acceptance(self):
        self.log.append(dict(kind='consumed', action='x', step=7, ms=3400))
        with self.assertRaises(ValueError):
            view.witness(self.check, self.log, [], 'complete')
        self.assertEqual(view.witness(self.check, self.log, self.acks, 'complete')['signed'], 3400)

    def test_approval_without_consumption(self):
        with self.assertRaises(ValueError):
            view.witness(self.check, self.log, self.acks, 'complete')

    def test_no_approval_after_review(self):
        self.log[0].update(kind='review', reason='panel_alarm')
        self.check.update(expected='alarm', predicted='alarm')
        with self.assertRaises(ValueError):
            view.witness(self.check, self.log, self.acks, 'panel_alarm')
        s = view.witness(self.check, self.log, [], 'panel_alarm')
        self.assertEqual(s['result'], '正确拒签')


class GradeBinding(unittest.TestCase):
    def test_scores_cannot_be_replaced(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from hashlib import sha256
        import json
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            p = Path(tmp)
            row = p/'面板.csv'
            row.write_bytes(b'x\r\n1\r\n')
            (p/'面板.json').write_text(json.dumps(dict(device=False, group='面板', missions=1,
                files={row.name: sha256(row.read_bytes()).hexdigest()})))
            self.assertEqual(view.grade_rows(p, '面板', '面板'), [{'x': '1'}])
            row.write_bytes(b'x\r\n0\r\n')
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                view.grade_rows(p, '面板', '面板')
