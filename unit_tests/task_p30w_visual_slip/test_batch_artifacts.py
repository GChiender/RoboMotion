"""Check pairing, actual simulated motion, frozen baseline and video provenance from the public outputs."""
import csv
import hashlib
import json
import math
from pathlib import Path
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'实验/P30W三机侧滑补偿'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class BatchArtifacts(unittest.TestCase):
    def test_both_controllers_ran_all_distinct_paired_starts_and_physical_slip_cases(self):
        manifest=Path(__file__).resolve().parent/'evidence/baseline-before.sha256'
        for line in manifest.read_text().splitlines():
            expected,name=line.split(maxsplit=1)
            self.assertEqual(digest(ROOT/name),expected)
        for scenario in ('none','left','right'):
            starts=set()
            for run in range(1,11):
                start_pair=[]
                for mode in ('baseline','comp'):
                    path=DATA/scenario/f'{run:02d}'/mode/'trace.csv'
                    self.assertTrue(path.is_file(),f'missing {path}')
                    with path.open() as f:
                        rows=list(csv.DictReader(f))
                    self.assertGreater(len(rows),1000)
                    self.assertTrue((path.parent/'meta.json').is_file())
                    visual=path.parent/'visual.jsonl'
                    with visual.open() as f:
                        accepted=[json.loads(s)['sources'] for s in f if s.strip()]
                    for key in ('front','rear','external'):
                        self.assertTrue(any(key in group for group in accepted))
                    start_pair.append([float(rows[0][k]) for k in
                                      ('x','y','yaw','est_x','est_y','est_yaw')])
                    vy=[float(r['actual_vy']) for r in rows if r['stage'] in ('outbound','return')]
                    if scenario=='none':
                        self.assertLess(max(map(abs,vy)),1e-8)
                    elif scenario=='left':
                        self.assertGreater(np.median(vy),0)
                    else:
                        self.assertLess(np.median(vy),0)
                    self.assertTrue(all(abs(float(r['vy']))<1e-10 for r in rows))
                    self.assertTrue(all(math.isfinite(float(r['cross_m'])) for r in rows))
                    self.assertIn('stop',{r['stage'] for r in rows})
                np.testing.assert_allclose(start_pair[0],start_pair[1],rtol=0,atol=1e-8)
                starts.add(tuple(start_pair[0][:3]))
            self.assertEqual(len(starts),10)

    def test_first_person_video_hashes_match_round_one_of_each_condition(self):
        with (DATA/'per_run.csv').open() as stream:
            scored=list(csv.DictReader(stream))
        for scenario in ('none','left','right'):
            fpv=DATA/'media'/f'{scenario}_01_FPV.mp4'
            self.assertTrue(fpv.is_file(),f'missing finished comparison: {fpv}')
            info=json.loads(fpv.with_suffix('.json').read_text())
            self.assertEqual(info['sha256'],digest(fpv))
            for mode in ('baseline','comp'):
                self.assertEqual(info['source_sha256'][mode],digest(DATA/scenario/'01'/mode/'trace.csv'))
                row=next(r for r in scored if r['scenario']==scenario and int(r['trial'])==1 and r['controller']==mode)
                self.assertAlmostEqual(info['narrow_min_cm'][mode],float(row['clearance_min_cm']),places=6)
            self.assertEqual(info['mount_yaw_deg'],0.)
            self.assertEqual(info['course_min_speed_mps'],.05)
            self.assertGreater(info['sim_duration_s'],300)
