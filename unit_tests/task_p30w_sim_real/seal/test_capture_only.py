"""Test the real argument parser and orchestration with no SDK, process or network."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
LAUNCHER = HERE.parents[2] / 'Tools/p30w_motion/motion'


class CaptureOnly(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=HERE)))
        self.session = root / 'session'
        self.urdf = root / 'fixture.urdf'
        self.urdf.write_bytes(b'<fixture/>')
        self.main = runpy.run_path(str(LAUNCHER))['main']
        self.settings = Mock(return_value=dict(device_name='P30W-C0-HW0D3', urdf=str(self.urdf)))
        self.compare = Mock(return_value=0)
        self.closed = Mock(return_value=(self.session, {}, self.urdf, 'digest'))
        self.events = Mock(return_value=0)
        self.cross = Mock(return_value=0)
        self.tunnel = Mock()
        self.tunnel.record.side_effect = self.fake_session
        self.code = 0
        self.raw = True
        self.markers = False
        self.run_process = stack.enter_context(patch('subprocess.run'))
        self.spawn = stack.enter_context(patch('subprocess.Popen'))
        stack.enter_context(patch.dict(sys.modules, tunnel=self.tunnel))
        stack.enter_context(patch.dict(self.main.__globals__, load_settings=self.settings,
                                      compare=self.compare, closed_session=self.closed,
                                      compare_command_events=self.events, cross_run=self.cross))
        stack.enter_context(patch.object(tempfile, 'tempdir', str(root)))
        stack.callback(os.umask, os.umask(0o077))

    def fake_session(self, cfg, session, args, launch, event):
        self.assertEqual(session, self.session)
        self.metadata = json.loads((session / 'session.json').read_bytes())
        (session / 'capture.json').write_text('{}')
        if self.raw:
            (session / 'raw').mkdir()
            (session / 'raw/000001.jsonl.gz').write_bytes(b'opaque')
        if self.markers:
            (session / 'markers.jsonl').write_text('{}')
        return self.code

    def invoke(self, *opts):
        argv = [str(LAUNCHER), 'record', str(self.session), *opts]
        self.out, self.err = io.StringIO(), io.StringIO()
        with patch.object(sys, 'argv', argv), redirect_stdout(self.out), redirect_stderr(self.err):
            try:
                return self.main()
            except SystemExit as error:
                return error.code

    def check_only(self):
        for mock in [self.compare, self.closed, self.events, self.cross]:
            mock.assert_not_called()
        self.assertIs(json.loads((self.session/'session.json').read_bytes())['capture_only'], True)
        self.assertIn('不分析', self.out.getvalue())
        self.assertNotIn('已验封', self.out.getvalue())
        for key in ['analysis', 'command_events', 'calibration', 'frozen-input.json']:
            self.assertFalse((self.session / key).exists())
        self.run_process.assert_called_once()
        self.assertEqual(self.run_process.call_args.args[0][-1], 'import zenoh')

    def test_closed_with_raw_skips_every_analysis(self):
        self.assertEqual(self.invoke('--capture-only'), 0, self.err.getvalue())
        self.assertIs(self.metadata.get('capture_only'), True)
        self.tunnel.validate_settings.assert_called_once()
        self.tunnel.record.assert_called_once()
        self.check_only()

    def test_marked_session_respects_exit_status(self):
        self.markers = True
        self.code = 7
        self.assertEqual(self.invoke('--capture-only'), 7)
        self.check_only()

    def test_no_packets_does_not_call_validation(self):
        self.raw = False
        self.code = 13
        self.assertEqual(self.invoke('--capture-only'), 13)
        self.check_only()

    def test_mocked_external_recorder_has_same_opt_out(self):
        child = self.spawn.return_value
        child.wait.return_value = 4
        child.poll.return_value = 4
        with patch('signal.signal'):
            self.assertEqual(self.invoke('--endpoint', '127.0.0.1:10000', '--capture-only'), 4)
        self.spawn.assert_called_once()
        self.tunnel.record.assert_not_called()
        self.check_only()

    def test_conflict_before_config_or_transport(self):
        for args in [('--capture-only', '--profile', 'missing'), ('--profile', 'missing', '--capture-only')]:
            with self.subTest(order=args[0]):
                self.assertEqual(self.invoke(*args), 2)
                error = self.err.getvalue().splitlines()[-1]
                self.assertIn('--capture-only', error)
                self.assertIn('--profile', error)
                self.settings.assert_not_called()
                self.tunnel.validate_settings.assert_not_called()
                self.tunnel.record.assert_not_called()
                self.run_process.assert_not_called()
                self.spawn.assert_not_called()
                self.assertFalse(self.session.exists())

    def test_default_keeps_full_analysis(self):
        self.assertEqual(self.invoke(), 0)
        self.assertNotIn('capture_only', self.metadata)
        self.compare.assert_called_once()
        self.closed.assert_called_once()
        self.events.assert_called_once()
        self.cross.assert_called_once()
        self.assertTrue(self.cross.call_args.kwargs['previous'])
        self.assertIsNone(self.cross.call_args.kwargs['profile'])

    def test_profile_keeps_frozen_snapshot_and_no_auto_fit(self):
        profile = self.urdf.with_suffix('.json')
        profile.write_bytes(b'fixture')
        self.assertEqual(self.invoke('--profile', str(profile)), 0)
        self.assertNotIn('capture_only', self.metadata)
        self.compare.assert_called_once()
        self.events.assert_called_once()
        self.cross.assert_called_once()
        self.assertFalse(self.cross.call_args.kwargs['previous'])
        self.assertEqual(self.cross.call_args.kwargs['profile'].read_bytes(), b'fixture')
