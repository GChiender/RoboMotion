import unittest,hashlib,tempfile
from pathlib import Path
from s2r_settle import catalog

class Catalog(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name)
        self.csv=self.root/'data.csv'
        self.csv.write_bytes(b'hi')
        self.line=hashlib.sha256(b'hi').hexdigest()+'  ./data.csv\n'
        self.sums=self.root/'SHA256SUMS'
        self.sums.write_text(self.line)

    def test_good(self):
        self.assertEqual(list(catalog.check(self.root)),[self.csv])

    def test_missing(self):
        self.csv.write_bytes(b'bye')
        with self.assertRaises(ValueError):catalog.check(self.root)

    def test_extra(self):
        (self.root/'copy').write_bytes(b'unindexed')
        with self.assertRaises(ValueError):catalog.check(self.root)

    def test_repeated(self):
        self.sums.write_text(self.line*2)
        with self.assertRaises(ValueError):catalog.check(self.root)

    def test_link(self):
        (self.root/'alias').symlink_to(self.csv)
        with self.assertRaises(ValueError):catalog.check(self.root)
