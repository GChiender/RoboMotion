"""Automatic training must not open a capture-only session after reading its manifest."""
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[2] / 'Tools/p30w_motion'


class PriorSessions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with patch.object(sys, 'path', [str(TOOLS), *sys.path]):
            # Load the real split checker outside the mocks so NumPy stays loaded.
            __import__('calibration_sessions')
            with patch.dict(sys.modules, calibration_fit=Mock(), calibration_report=Mock(), dynamics=Mock()):
                self.run = runpy.run_path(str(TOOLS/'cross_calibration.py'))['run']
        self.api = self.run.__globals__
        self.rows = {}
        self.inspect = Mock(side_effect=self.rows.__getitem__)
        self.api['inspect_session'] = self.inspect
        self.current = self.session('current', 100)

    def session(self, label, t, **flags):
        folder = self.root / label
        folder.mkdir()
        meta = dict(source_kind='real', device='P30W-C0-HW0D3', urdf_sha256='a'*64,
                    host_unix_ns=t, **flags)
        (folder/'session.json').write_text(json.dumps(meta))
        info = dict(meta, start_unix_ns=t, id=label, origin=label, analysis_status='complete',
                    raw_hashes=[label], window_hashes=[], board_range=[t,t])
        self.rows[folder] = SimpleNamespace(root=folder, info=info)
        return self.rows[folder]

    def test_blind_capture_not_inspected_even_with_analysis(self):
        self.session('blind', 10, capture_only=True)
        selected, _ = self.api['previous_sessions'](self.current)
        self.inspect.assert_not_called()
        self.assertEqual(selected, [])

    def test_default_and_false_keep_original_order(self):
        legacy = self.session('legacy', 20)
        ordinary = self.session('ordinary', 10, capture_only=False)
        self.session('later', 101)
        self.assertEqual(self.api['previous_sessions'](self.current), ([ordinary,legacy], []))
        self.assertEqual(self.inspect.call_args_list, [call(legacy.root), call(ordinary.root)])

    def test_explicit_training_still_uses_original_split_check(self):
        chosen = self.session('manual', 10, capture_only=True)
        args = SimpleNamespace(out=self.root/'out', urdf='mock', profile=None, prior_siblings=False,
                               holdout=[self.current.root], train=[chosen.root])
        self.api['load_model'].return_value.sources = {'urdf_sha256': self.current.info['urdf_sha256']}
        self.api['check_split'] = Mock(side_effect=ValueError('stop before fitting'))
        with self.assertRaisesRegex(ValueError, 'stop before fitting'):
            self.run(args)
        self.assertEqual(self.inspect.call_args_list, [call(self.current.root), call(chosen.root)])
        self.api['check_split'].assert_called_once_with([chosen.info], [self.current.info])
