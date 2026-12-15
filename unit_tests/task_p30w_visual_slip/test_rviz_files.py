import hashlib
import json
from pathlib import Path
import unittest

DATA=Path(__file__).resolve().parents[2]/'实验/P30W三机侧滑补偿'


class NativeRviz(unittest.TestCase):
    def test_first_pair_of_each_condition_is_fully_rendered_and_has_three_directions(self):
        for scenario in ('none','left','right'):
            with self.subTest(scenario=scenario):
                prefix=DATA/'media'/f'{scenario}_01_RViz'
                file=prefix.with_suffix('.mp4')
                self.assertTrue(file.is_file(), f'{file.name} missing')
                report=json.loads(prefix.with_suffix('.json').read_text())
                self.assertEqual(report['sha256'],hashlib.sha256(file.read_bytes()).hexdigest())
                self.assertEqual(report['renderer'],'RViz 2 native screenshot / MarkerArray + sensor_msgs/Image')
                self.assertEqual(report['duration_sim_s'],max(src['end_s'] for src in report['source_traces']))
                self.assertGreater(report['duration_sim_s'],300.)
                self.assertEqual(report['verified_on_screen'],report['fully_decoded_frames'])
                self.assertGreater(report['fully_decoded_frames'],900)
                glyphs=report['verified_encoded_glyphs']
                self.assertEqual(glyphs['body'],glyphs['optical'])
                self.assertGreater(glyphs['course_absent'],0)
                self.assertEqual(glyphs['course']+glyphs['course_absent'],glyphs['body'])
                self.assertEqual(report['optical']['mount_yaw_rad'],0.)
                for mode,src in zip(('baseline','comp'),report['source_traces']):
                    path=Path(scenario)/'01'/mode/'trace.csv'
                    self.assertEqual(src['path'],str(path))
                    self.assertEqual(hashlib.sha256((DATA/path).read_bytes()).hexdigest(),src['sha256'])
