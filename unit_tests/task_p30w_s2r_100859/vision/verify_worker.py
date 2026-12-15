"""Run from p30-sim2sim without OpenCV. No device or network."""
import hashlib,json,tempfile,time,sys,unittest
from pathlib import Path
import numpy as np
from s2r_vision import ReplayCamera
from s2r_vision.pixels import PixelReplayCamera

ROOT=(Path.home() / 'Workspace/RoboDog/实验')
NAME='手动双向三圈_20261212T100859Z'
RAW=ROOT/'P30W_运动采集'/NAME
OUT=ROOT/'P30W_仿真训练'/NAME/'视觉'


class Helper(unittest.TestCase):
    def test_worker_consistency(self):
        for camera in ('video2','video0'):
            t0=time.perf_counter()
            with PixelReplayCamera(OUT,RAW,camera) as cam:
                startup=(time.perf_counter()-t0)*1000.
                self.assertEqual(cam.backend,'local_worker')
                cache=ReplayCamera(OUT,camera)
                periods=[]
                results=[]
                for direction in (1,-1):
                    for yaw in range(-180,180,5):
                        obs=cam.observe(yaw,60,direction)
                        for k,v in cache.observe(yaw,60,direction).items():
                            self.assertEqual(obs[k],v)
                        periods.append(obs['latency_ms'])
                        results.append(obs['frame_id'])
                print(json.dumps(dict(camera=camera,frames=len(periods),unique_frames=len(set(results)),
                     startup_ms=startup,median_ms=float(np.median(periods)),p95_ms=float(np.percentile(periods,95)),
                     max_ms=float(max(periods))),allow_nan=False))
            self.assertFalse(cam.observe(0,60)['valid'])

    def test_no_raw_frames(self):
        with tempfile.TemporaryDirectory() as d, PixelReplayCamera(OUT,d) as cam:
            obs=cam.observe(30,60)
            self.assertIsNone(obs["error_deg"])
            self.assertFalse(obs["valid"])

    def test_worker_exit_invalid(self):
        with PixelReplayCamera(OUT,RAW) as cam:
            cam._decoder.proc.terminate()
            cam._decoder.proc.wait(timeout=2)
            for _ in range(2):
                try:
                    result=cam.observe(30,60)
                except OSError as exc:
                    self.fail(f"worker failure must return invalid instead of escaping: {exc}")
                self.assertFalse(result['valid'])
                self.assertIsNone(result['error_deg'])


if __name__=='__main__':
    unittest.main()
