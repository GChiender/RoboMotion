from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from s2r_endtour import vault as v

class Raw(TestCase):
    def test_classification(self):
        self.assertEqual(v.kind('raw/000010.jsonl.gz'),'telemetry')
        self.assertEqual(v.kind('raw/000030.jsonl.gz.partial'),'partial')
        self.assertEqual(v.kind('同步影像/video0/0000101.mjpg'),'video0')
        for p in ('tunnel.jsonl','/raw/000010.jsonl.gz','合成/raw/000001.jsonl.gz','raw/../000002.jsonl.gz',
            '同步影像/video2/a.jsonl','raw//000002.jsonl.gz','同步影像/video2/1234567.mkv','tag.hex','x/commands.jsonl'):
            self.assertIsNone(v.kind(p))
    def test_mirror(self):
        with TemporaryDirectory() as d:
            p=Path(d);src=p/'source';src.write_bytes(b'x'*77000)
            f=p/'private'/'001';info=v.copy(src,f)
            self.assertEqual(info[0],77000)
            self.assertEqual(f.stat().st_mode&0o777,0o400)
            with self.assertRaises(FileExistsError):v.copy(src,f)
            with self.assertRaises(ValueError):v.copy(src,p/'wrong',(77000,'0'*64))
            a=p/'link';a.symlink_to(src)
            with self.assertRaises(ValueError):v.copy(a,p/'other')
            k=p/'alias';k.symlink_to(f.parent)
            with self.assertRaises(ValueError):v.copy(src,k/'other')
            self.assertEqual(v.copy(f,p/'ok',info),info)
    def test_only_bound_restore(self):
        self.assertFalse(v.allowed('A','../A/raw/000001.jsonl.gz'))
        self.assertFalse(v.allowed('Z','raw/000001.jsonl.gz'))
        self.assertFalse(v.allowed('A','raw/000030.jsonl.gz.partial'))
        self.assertTrue(v.allowed('B','raw/000030.jsonl.gz.partial'))
