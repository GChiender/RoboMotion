import unittest
from audit import kinds,classify
from pathlib import Path
from tempfile import TemporaryDirectory
class Scope(unittest.TestCase):
    def test_source(self):
        self.assertEqual(kinds('raw/000001.jsonl.gz'),'main')
        self.assertEqual(kinds('定向遥测实录/raw/000001.jsonl.gz'),'direct')
        self.assertEqual(kinds('同步影像/video0/0000001.mjpg'),'v0_image')
        self.assertEqual(kinds('同步影像/video2/0000111.jsonl'),'v2_index')
        self.assertEqual(kinds('raw/000030.jsonl.gz.partial'),'partial')
    def test_reject(self):
        for name in ('合成/raw/000011.jsonl.gz','../raw/000001.jsonl.gz','raw/00001.jsonl.gz','raw/a.jsonl.gz',
                     '同步影像/video1/0000001.mjpg','同步影像/video2/events.jsonl','同步影像/video0/0000001.mkv'):
            self.assertIsNone(kinds(name))
    def test_link(self):
        with TemporaryDirectory(dir='.') as tmp:
            leaf=Path(tmp).resolve()/'data';leaf.write_bytes(b'abc')
            link=leaf.with_name('redirect');link.symlink_to(leaf)
            with self.assertRaises(ValueError):classify(link,'data',{})
