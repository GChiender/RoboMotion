from pathlib import Path
import json, tempfile,unittest,shutil
from s2r_vision.pixels import PixelReplayCamera
from s2r_vision import ReplayCamera
from verify_replay import OUT,RAW


class PixelReplay(unittest.TestCase):
    def test_missing_raw_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            cam=PixelReplayCamera(OUT,d)
            r=cam.observe(5,60)
            self.assertFalse(r["valid"])
            self.assertIsNone(r["estimate_deg"])
            self.assertIsNone(r["error_deg"])

    def test_tampered_bank_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for file in ['vision.json','observations.jsonl']:
                shutil.copy(OUT/file,d)
            (Path(d)/'banks.npz').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                PixelReplayCamera(d,RAW)

    def test_frame_estimate_cannot_read_predictions(self):
        for camera_id in ('video2','video0'):
            cam=PixelReplayCamera(OUT,RAW,camera_id)
            cache=ReplayCamera(OUT,camera_id)
            for direction,batch in cam._sweeps.items():
                for _,row in batch:
                    self.assertNotIn("estimate_deg",row)
                    self.assertNotIn("confidence",row)
                    self.assertNotIn("orientation_deg",row)
                for angle in range(-180,180,15):
                    expected=cache.observe(angle,60,direction)
                    actual=cam.observe(angle,60,direction)
                    for k in ('frame_id','estimate_deg','confidence','error_deg','valid'):
                        self.assertEqual(expected[k],actual[k])


if __name__=='__main__':
    unittest.main()
