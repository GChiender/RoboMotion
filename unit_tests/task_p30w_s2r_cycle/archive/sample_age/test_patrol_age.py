from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'Tools/p30w_archive'))
import patrol_age as p


class SampleAge(unittest.TestCase):
    def test_A(self):
        files = p.expected({'P01-3.png', 'P36-2.png'})
        self.assertEqual(len(files), 112)
        self.assertTrue({'P36.json.gz', 'P23.npz', 'P01.json', 'controller.json', 'results.json'} <= files)
        with self.assertRaises(ValueError):
            p.expected({'P37-1.png'})

    def test_B(self):
        self.assertEqual(p.key('P32-2.png'), '2026-12-12/图像/采样时差_巡检36_01/仿真/P32-2.png')
        self.assertTrue(p.key('P31.json.gz').endswith('/P31.jsonl.gz'))
        for bad in ('/homes/file.json', 'P37.json', '../P03.json', 'P03.py', 'P30-4.png', 'secret.json'):
            with self.assertRaises(ValueError):
                p.key(bad)

    def test_C(self):
        with tempfile.TemporaryDirectory() as td:
            file = Path(td) / 'SHA256SUMS'
            file.write_text('a'*64 + '  results.json\n')
            with self.assertRaises(ValueError):
                p.verify_manifest(file)
