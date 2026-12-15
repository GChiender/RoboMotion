import unittest
import numpy as np
from s2r_vision.appearance import ViewBank


def texture(n):
    x=np.random.default_rng(n).integers(0,255,(16,24,3),dtype=np.uint8)
    return x.repeat(8,axis=0).repeat(8,axis=1)


class Appearance(unittest.TestCase):
    def setUp(self):
        self.bank=ViewBank([(texture(i),angle) for i,angle in enumerate([30,120,210,300])])

    def test_known(self):
        result=self.bank.recognize(texture(2))
        self.assertTrue(result["valid"])
        self.assertAlmostEqual(result["estimate_deg"],-150.0,places=2)
        self.assertGreater(result["confidence"],0.5)

    def test_empty_dissimilar_and_conflicting(self):
        for image in (None,np.zeros((300,400,3),np.uint8),texture(12)):
            with self.subTest(image_type=type(image)):
                r=self.bank.recognize(image)
                self.assertFalse(r["valid"])
                self.assertIsNone(r["estimate_deg"])
        dup=ViewBank([(texture(1),0.0),(texture(1),90.0)])
        self.assertFalse(dup.recognize(texture(1))["valid"])

    def test_wrap_near_pi(self):
        dup=ViewBank([(texture(1),179.0),(texture(1),-179.0),(texture(2),90.0)])
        result=dup.recognize(texture(1))
        self.assertTrue(result["valid"])
        self.assertAlmostEqual(abs(result["estimate_deg"]),180.0,places=2)

class Replay(unittest.TestCase):
    def setUp(self):
        import tempfile,json
        from pathlib import Path
        from s2r_vision import ReplayCamera
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root=Path(folder.name)
        rows=[]
        for seq,truth,angle,turn in [(1,179,172,'05_CCW'),(2,10,None,'05_CCW'),(3,178,-177,'06_CW')]:
            rows.append(dict(sequence=seq, camera='video2', frame_id=f'video2:{seq}',
                             observed_board_ns=seq+1,orientation_deg=truth,estimate_deg=angle,
                             valid=angle is not None,confidence=.87 if angle is not None else .11,
                             turn=turn,reason='ok' if angle is not None else 'no_image_features'))
        (root/'observations.jsonl').write_text("".join(json.dumps(r)+"\n" for r in rows))
        self.camera=ReplayCamera(root)

    def test_only_pixels_set_estimate(self):
        r=self.camera.observe(539,-176)
        self.assertTrue(r['valid'])
        self.assertEqual(r['frame_id'],'video2:1')
        self.assertEqual(r['estimate_deg'],172.)
        self.assertAlmostEqual(r['error_deg'],12.)
        self.assertNotIn('orientation_deg',r)
        self.assertEqual(self.camera.observe(-181,100)['estimate_deg'],172.)
        self.assertEqual(self.camera.observe(178,177,-1)['error_deg'],-6)
        self.assertEqual(self.camera.observe(178,177,0)['error_deg'],-6)

    def test_no_match_and_no_record(self):
        for yaw in [10,50,np.nan]:
            with self.subTest(yaw=yaw):
                r=self.camera.observe(yaw,90)
                self.assertFalse(r['valid'])
                self.assertIsNone(r['error_deg'])
                self.assertIsNone(r['estimate_deg'])
