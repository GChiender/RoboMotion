"""Offline export check for a real quiet window and an interval with confirmed gaps."""
from pathlib import Path
import tempfile
import unittest
import json
import sys
import gzip

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'Tools/p30w_motion'))
from 分动作采集 import export_action
from auto_action_data import _arbitration

SESSION = Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集/静态双摄_20261212T092827Z'


class RealClips(unittest.TestCase):
    def examine(self, offset, expected):
        self.assertEqual(json.loads((SESSION/'session.json').read_text())['capture_id'],
                         'f5e7ae85e03f4626ad52a6aa0368d212')
        state = json.loads((SESSION/'capture.json').read_text())
        self.assertEqual(state['state'],'completed')
        start = state['start_mono_ns'] + offset * 1_000_000_000
        end = start + 5_200_000_000
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            exported = export_action(SESSION,'静态核验',start,end,SESSION,work/'data')
            arb = _arbitration(SESSION,start,end,work)
            print(json.dumps(dict(offset_s=offset,manifest=exported,arb=arb),ensure_ascii=False))
            self.assertEqual(arb['nonzero'], 0)
            self.assertEqual(arb['status'],'exported')
            self.assertEqual(exported['status'],expected)
            self.assertTrue((work/'data/raw.jsonl.gz').is_file())
            self.assertGreaterEqual(min(exported['frame_counts'].values()),50)
            with gzip.open(work/'data/逐帧IMU.jsonl.gz','rt') as rows:
                frames = list(map(json.loads,rows))
            self.assertEqual(len(frames),sum(exported['frame_counts'].values()))
            self.assertTrue(all(row['board_match_status'] in ('matched','matched_host_jitter')
                                for row in frames))
            if expected == 'incomplete':
                self.assertGreater(exported['issues']['telemetry_interval'],0)
            self.assertEqual(export_action(SESSION,'静态核验',start,end,SESSION,work/'data'),exported)

    def test_quiet(self):
        self.examine(22,'exported')

    def test_gap(self):
        self.examine(50,'incomplete')


if __name__ == "__main__":
    unittest.main(verbosity=2)
