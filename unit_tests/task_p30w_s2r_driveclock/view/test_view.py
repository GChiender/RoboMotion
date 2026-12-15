"""Synthetic C-shaped records only. No field motion or production files."""
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from s2r_driveclock.board import render


class Board(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / '验证').mkdir()
        self.rows = []
        for i in range(8):
            for j, axis in enumerate(['FL', 'FR', 'RL', 'RR']):
                self.rows.append(dict(
                    clip=f'左转_{i+1:03d}', axis=axis,
                    real_motion_ms=10 + i + j, sim_motion_ms=8 + i + j,
                    real_target_ms=30 + i, sim_target_ms=33 + i,
                    real_phase='hold', sim_phase='walk',
                    events=4, paired=3, real_hits=3, base_hits=3, delay_hits=4,
                    real_p50_ms=9, base_p50_ms=3, delay_p50_ms=8.5,
                    base_mae_ms=6, delay_mae_ms=.5, null_hits=1, free_rmse=.12))
        self.rows[0].update(paired=1, base_mae_ms=12, real_motion_ms=0, sim_target_ms='', sim_phase='missing')
        self.summary = dict(clips=8, axes=32, events=128, paired=94, base_mae_ms=570 / 94,
                            delay_mae_ms=.5, null_hits=32)

    def page(self):
        folder = self.root / '验证'
        with (folder / '轴表.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        (folder / '汇总.json').write_text(json.dumps(self.summary), encoding='utf-8')
        return render(self.root)

    def test_v01_standalone(self):
        for r in self.rows[:4]:
            r['clip'] = '</script><i>动作</i>'
        page = self.page()
        self.assertIn('轮驱时序', page)
        self.assertNotIn('</script><i>', page)
        self.assertNotIn('@@DATA@@', page)
        self.assertEqual(page, self.page())

    def test_v02_corrupt(self):
        for key, bad in [('axis', 'RR'), ('real_motion_ms', 'NaN'), ('events', 42)]:
            with self.subTest(key=key):
                prior = self.rows[0][key]
                self.rows[0][key] = bad
                with self.assertRaises(ValueError):
                    self.page()
                self.rows[0][key] = prior
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.page()

    def test_v03_browser(self):
        page = self.root / '离线.html'
        page.write_text(self.page(), encoding='utf-8')
        check = Path(__file__).with_name('browser.mjs')
        result = subprocess.run(['node', str(check), str(page)], capture_output=True,
                                timeout=30, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        print(result.stdout.strip())

    def test_v04_mismatched_denominator(self):
        self.rows[1]['paired'] = 2
        with self.assertRaises(ValueError):
            self.page()
