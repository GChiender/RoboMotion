"""Read-only score audit for frozen visual replay results, run from project root."""
import csv
import gzip
import hashlib
import json
import unittest
from pathlib import Path
import cv2
import numpy as np
from s2r_vision import ReplayCamera
from s2r_vision.build import jpeg,decode,metrics,digest
from s2r_vision.appearance import ViewBank

ROOT=(Path.home() / 'Workspace/RoboDog/实验')
NAME='手动双向三圈_20261212T100859Z'
RAW=ROOT/'P30W_运动采集'/NAME
DATA=ROOT/'P30W_动作整理'/NAME
OUT=ROOT/'P30W_仿真训练'/NAME/'视觉'


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        cls.ref=[json.loads(row) for row in (OUT/'references.jsonl').read_text().splitlines()]
        cls.obs=[json.loads(row) for row in (OUT/'observations.jsonl').read_text().splitlines()]
        cls.report=json.loads((OUT/'vision.json').read_text())

    def test_real_split(self):
        with gzip.open(DATA/'双路逐帧IMU索引.csv.gz','rt') as stream:
            index={r['camera']+':'+r['sequence']:r for r in csv.DictReader(stream)
                   if r['windows'].split('|')[0] in ('03_CCW','04_CW','05_CCW','06_CW')}
        ids={r['frame_id'] for r in self.ref+self.obs}
        self.assertEqual(len(ids),805)
        self.assertEqual(len(self.ref),407)
        self.assertEqual(len(self.obs),398)
        self.assertEqual(ids,set(index))
        self.assertLess(max(r['observed_board_ns'] for r in self.ref),min(r['observed_board_ns'] for r in self.obs))
        self.assertFalse({r['jpeg_sha256'] for r in self.ref}&{r['jpeg_sha256'] for r in self.obs})
        for row in self.obs+self.ref:
            recorded=index[row['frame_id']]
            self.assertEqual(int(recorded['board_unix_ns']),row['observed_board_ns'])
            self.assertEqual(int(recorded['imu_board_ns']),row['imu_ns'])
            self.assertEqual(recorded['windows'].split('|')[0],row['turn'])
            self.assertEqual(recorded['status'],'matched')

    def test_reproduce_all_frozen_pixels(self):
        self.assertEqual(self.report['bank_sha256'],digest(OUT/'banks.npz'))
        self.assertEqual(self.report['observation_sha256'],digest(OUT/'observations.jsonl'))
        def read(r):
            data=jpeg(RAW,r)
            self.assertEqual(hashlib.sha256(data).hexdigest(), r['jpeg_sha256'])
            return decode(data)
        with np.load(OUT/'banks.npz',allow_pickle=False) as frozen:
            for camera in ('video2','video0'):
                bank=ViewBank((read(r),r['orientation_deg']) for r in self.ref if r['camera']==camera)
                np.testing.assert_array_equal(frozen[camera+'_descriptors'],bank.descriptors)
                np.testing.assert_array_equal(frozen[camera+'_orientation_deg'],bank.labels)
                for r in self.obs:
                    if r['camera']!=camera:
                        continue
                    out=bank.recognize(read(r))
                    self.assertEqual(r['valid'],out['valid'])
                    self.assertEqual(r['estimate_deg'],out['estimate_deg'])
                    self.assertEqual(r['confidence'],out['confidence'])
                for value in (0,128,255):
                    self.assertFalse(bank.recognize(np.full((720,1280,3),value,np.uint8))['valid'])
        self.assertEqual(metrics(self.obs),self.report['combined'])

    def test_replay_rotation_grid(self):
        lut={r["frame_id"]:r for r in self.obs}
        for cam_id in ('video0','video2'):
            cam=ReplayCamera(OUT,cam_id)
            for heading in range(-180,180):
                for direction in (-1,1):
                    obs=cam.observe(heading,23.8,direction)
                    row=lut[obs['frame_id']]
                    self.assertTrue(row['turn']==('05_CCW' if direction>0 else '06_CW'))
                    self.assertEqual(obs['estimate_deg'],row['estimate_deg'])
                    if obs['valid']:
                        self.assertAlmostEqual(obs['error_deg'],(23.8-row['estimate_deg']+180)%360-180)
                    self.assertEqual(obs,cam.observe(heading+720,23.8,0))
                    self.assertNotIn('orientation_deg',obs)


if __name__=='__main__':
    unittest.main()
