from pathlib import Path
import tempfile
import unittest
from s2r_frontier.bundle import safe_copy, check, sha, relative

class Backup(unittest.TestCase):
    def test_round_trip_no_clobber(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            source=root/'raw';file=root/'copy/data'
            source.write_bytes(b'first')
            safe_copy(source,file)
            source.write_bytes(b'different')
            with self.assertRaises((FileExistsError,ValueError)):safe_copy(source,file)
            self.assertEqual(file.read_bytes(),b'first')

    def test_altered_copy(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            raw=root/'x'
            raw.write_bytes(b'first')
            (root/'SHA256SUMS').write_text(sha(raw)+'  x\n')
            self.assertEqual(len(check(root)),1)
            raw.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):check(root)

    def test_no_alias(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            s=root/'src';s.write_bytes(b'ok')
            (root/'alias').symlink_to(s)
            with self.assertRaises(ValueError):safe_copy(root/'alias',root/'copy')
            with self.assertRaises(ValueError):safe_copy(s,root/'alias')
    def test_relative(self):
        for path in ('/abc','../x','group/../../test',''):
            with self.assertRaises(ValueError):relative(path)
