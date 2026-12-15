from pathlib import Path
import contextlib
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'Tools/p30w_archive'))
import backup as b
import patrol_queue as q


class Integrity(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.f = self.root / 'demo.json'
        self.f.write_text('{}')
        self.rows = [(self.f, b.route('data.json','仿真'))]
        report = b.delivery.deliver(b.Trial(self.root / 'trial'), self.rows, self.root / 'offline', progress=lambda _: None)
        self.test = dict(report, state='offline_rehearsal_verified', remote_uploaded=False)

    def test_A_verified(self):
        self.assertEqual(set(q.verify(self.rows, self.test)), {self.f})

    def test_B_modified(self):
        for k, v in [('manifests', {}), ('manifest_sha256','0'*64), ('file_count',3),
                     ('total_bytes',10), ('remote_uploaded',True), ('state','verified')]:
            with self.assertRaises(ValueError):
                q.verify(self.rows,dict(self.test, **{k:v}))
        with self.assertRaises(ValueError):
            q.pin(self.f, '0'*64)
        with self.assertRaises(ValueError):
            q.verify([(self.f,'/homes/data.json')], self.test)

    def test_C_swapped(self):
        versions = q.verify(self.rows, self.test)
        self.f.write_text('changed')
        with self.assertRaises(ValueError):
            q.unchanged(versions)


    def test_G_reject_swap_and_unknown_before_remote(self):
        versions = q.verify(self.rows, self.test)
        remote = Mock()
        target = q.SealedTarget(remote, self.rows, self.test, versions)
        with self.assertRaises(ValueError):
            target.check(b.route('other.json','仿真'))
        self.f.write_text('changed')
        with self.assertRaises(ValueError):
            target.check(self.rows[0][1])
        remote.check.assert_not_called()

    def test_H_reuse_and_conflict(self):
        versions = q.verify(self.rows, self.test)
        trial = b.Trial(self.root / 'isolated')
        def deliver():
            target = q.SealedTarget(trial, self.rows, self.test, versions)
            return b.delivery.deliver(target, self.rows, self.root / 'receipts',progress=lambda _: None)
        self.assertEqual(deliver()['uploaded'], 1)
        self.assertEqual(deliver()['reused'], 1)
        dst = trial.target(self.rows[0][1])
        dst.write_bytes(b'conflict')
        with self.assertRaises(ValueError):
            deliver()
        self.assertEqual(dst.read_bytes(), b'conflict')


    def test_I_existing_never_written(self):
        versions = q.verify(self.rows, self.test)
        remote = Mock()
        remote.check.return_value = (2,b.ar.checksum(self.f))
        target = q.SealedTarget(remote, self.rows, self.test, versions)
        key = self.rows[0][1]
        target.check(key)
        with self.assertRaises(ValueError):
            target.add(key, self.f)
        remote.add.assert_not_called()


class UploadScope(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.rows = [[(root / str(i), str(i))] for i in range(4)]
        self.tests = [dict(manifest_sha256=str(i), state='verified', total_bytes=1, file_count=1,
                           manifests={'file': str(i)}) for i in range(4)]
        self.plans = [(root, self.rows[i], self.tests[i]) for i in range(4)]
        self.queue = Mock(return_value=contextlib.nullcontext([(*p, {}) for p in self.plans]))
        self.remote = Mock()
        self.remote.root_ok = True
        self.remote.physical = '/test' + b.NASROOT[5:]
        self.factory = Mock(return_value=self.remote)
        self.send = Mock(side_effect=self.tests)
        for patcher in (
            patch('builtins.print'),
            patch.object(b,'ROOT',root), patch.object(b,'collect',return_value=[]),
            patch.object(b,'audited',return_value=self.plans[0]),
            patch.object(b,'sim_batches',return_value=self.plans[1:2]),
            patch.object(q,'complete',self.queue), patch.object(b.nas,'DSM',self.factory),
            patch.object(b.sys.stdin,'isatty',return_value=True), patch('builtins.input',return_value='mock'),
            patch.object(b.getpass,'getpass',return_value='simulated'), patch.object(b.delivery,'deliver',self.send),
            patch.object(b,'write_json')):
            self.stack.enter_context(patcher)

    def test_D_combined_one_login(self):
        b.upload(include_patrol=True)
        self.assertEqual([c.args[1] for c in self.send.call_args_list], self.rows)
        self.queue.assert_called_once_with(self.plans[:2])
        self.remote.login.assert_called_once()
        self.remote.confirm_root.assert_called_once()
        self.remote.close.assert_called_once()

    def test_D_original(self):
        b.upload()
        self.assertEqual([c.args[1] for c in self.send.call_args_list], self.rows[:2])
        self.queue.assert_not_called()

    def test_E_no_connection_after_rejected_preflight(self):
        self.queue.side_effect = ValueError('bad pin')
        with self.assertRaises(ValueError):
            b.upload(include_patrol=True)
        self.factory.assert_not_called()
        self.send.assert_not_called()

    def test_F_stop_on_wrong_manifest(self):
        self.send.side_effect = [self.tests[0], self.tests[1], self.tests[3]]
        with self.assertRaises(ValueError):
            b.upload(include_patrol=True)
        self.assertEqual(self.send.call_count, 3)
        self.remote.close.assert_called_once()
