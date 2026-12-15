from unittest import TestCase
from s2r_endtour import extend
class Extend(TestCase):
    def test_only(self):
        self.assertEqual(extend.destination('A','raw/000001.jsonl.gz'),'2026-12-11/运控/P30W-C0-HW0D3_A_20261211T092739_087264209Z/raw/000001.jsonl.gz')
        self.assertIn('2026-12-12/图像/',extend.destination('C','同步影像/video0/0000011.mjpg'))
        for s,k in [('D','raw/000001.jsonl.gz'),('B','raw/000030.jsonl.gz.partial'),('C','../../homes'),('G','/tmp/raw/000001.jsonl.gz'),('C','定向遥测/接收边沿.bin')]:
            with self.assertRaises(ValueError):extend.destination(s,k)
    def test_ready(self):
        entries=extend.records()
        self.assertEqual(len(entries),4208)
        self.assertEqual(len(set(k for f,k in entries)),4208)
        self.assertEqual(sum(f.stat().st_size for f,k in entries),42458953716)
