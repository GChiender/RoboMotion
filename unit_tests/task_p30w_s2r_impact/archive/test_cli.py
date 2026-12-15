import json
import struct
import subprocess
import sys
import zlib
from unittest.mock import patch
import numpy as np

from samples import Sample, digest
from s2r_impact import archive_local as arc


def png():
    def chunk(kind, content):
        return struct.pack('>I', len(content)) + kind + content + struct.pack('>I', zlib.crc32(kind + content))

    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(b'\0\0')) + chunk(b'IEND', b''))


class Entry(Sample):
    def test_a08_cli(self):
        np.savez(self.root / 'trace.npz', values=np.arange(3))
        (self.root / 'station1.png').write_bytes(png())
        (self.root / 'archive.csv').write_text('value\n1\n')
        (self.root / 'events.jsonl').write_text('{}\n{}\n')
        (self.root / 'map.json').write_text('{"site":1}\n')
        self.seal()
        cli = [sys.executable, '-B', '-m', 's2r_impact.archive_local']
        anchor = self.base / '锚点.json'
        report = self.base / '回读.json'
        out = subprocess.check_output([*cli, 'freeze', self.backup, self.expected, '--report', anchor])
        self.assertEqual(json.loads(out), json.loads(anchor.read_text()))
        self.assertFalse(json.loads(out)['remote_uploaded'])
        out = subprocess.check_output([*cli, 'materialize', self.backup, self.out, anchor, '--report', report])
        self.assertEqual(json.loads(out), json.loads(report.read_text()))
        self.assertEqual(json.loads(out)['restored_paths'], 8)
        for p in self.root.rglob('*'):
            if p.is_file():
                self.assertEqual(digest(p), digest(self.out / p.relative_to(self.base)))
        collision = subprocess.run([*cli, 'freeze', self.backup, self.expected, '--report', report],
                                   capture_output=True)
        self.assertNotEqual(collision.returncode, 0)
        self.assertIn('report exists', collision.stderr.decode())
        self.assertEqual(json.loads(out), json.loads(report.read_text()))

    def test_a08_chain_interface_only(self):
        from s2r_reserve import restore as reserve
        visible, crossing = reserve.previous, reserve.previous.prior
        base = crossing.base
        calls = []

        def load(backup, out, prior=None):
            self.assertEqual((backup, out), (self.backup, self.out))
            calls.append(prior)
            return dict(new_paths=[0, 2639, 1446, 2118][len(calls) - 1],
                        files=36454, sqlite_sha256=reserve.SQLITE)

        anchor = arc.freeze(self.backup, self.expected)
        with patch.object(base, 'restore', load), patch.object(crossing, 'delta', load), \
                patch.object(visible, 'delta', load), patch.object(reserve, 'delta', load):
            result = arc.recover(self.backup, self.out, anchor)
        self.assertEqual(calls, [None, self.out / 'full.sqlite3', self.out / 'crossing.sqlite3',
                                 self.out / 'visible.sqlite3'])
        self.assertEqual(result['restored_paths'], 36457)
        self.assertEqual(result['restored_trees'], 19)
        self.assertEqual(result['previous_versions'], [base.VERSION, crossing.VERSION, visible.VERSION, reserve.VERSION])
        self.assertEqual(digest(self.out / arc.ROOT / 'SHA256SUMS'), self.expected)
