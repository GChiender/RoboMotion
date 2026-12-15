import hashlib
import tempfile
import unittest
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Sample(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.backup = self.base / '备份'
        self.backup.mkdir()
        self.root = self.base / '视觉/突现制动01'
        self.root.mkdir(parents=True)
        self.out = self.base / '空目录'
        self.out.mkdir()
        self.a = self.root / 'axle/后轮.md'
        self.b = self.root / 'stream/双路.md'
        for p in (self.a, self.b):
            p.parent.mkdir()
            p.write_text('相同样本\n')
        self.sums = self.root / 'SHA256SUMS'
        self.seal()

    def seal(self):
        self.sums.write_text(''.join(
            f'{digest(p)}  {p.relative_to(self.root)}\n'
            for p in sorted(self.root.rglob('*')) if p.is_file() and p != self.sums))
        self.expected = digest(self.sums)
