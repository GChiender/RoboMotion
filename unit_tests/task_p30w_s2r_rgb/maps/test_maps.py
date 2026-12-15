import os
from pathlib import Path
import unittest

from s2r_rgb import maps


class Layout(unittest.TestCase):
    def test_planar(self):
        h = maps.footprint
        signature = h([6, 4], [[1, 1, 3, 2, 1]])
        self.assertEqual(signature, h([4, 6], [[1, 2, 2, 3, 2], [1, 1, 2, 2, 1]]))
        self.assertEqual(signature, h([6, 4], [[3, 1, 5, 2, 1]]))
        self.assertNotEqual(signature, h([6, 4], [[1.1, 1, 3, 2, 1]]))
        with self.assertRaises(ValueError):
            h([6, 4], [[1.01, 1, 3, 2, 1]])

    def test_digest(self):
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            maps.checked(Path(__file__), 'f' * 64)

    def test_model(self):
        layout = dict(size=[6, 4], start=[1, 1], boxes=[[1, 1, 3, 2, 1]])
        xml = """<mujoco><worldbody>
          <body name="base_link" pos="1 1 0.6"/>
          <geom name="floor" type="plane"/>
          <geom name="room_0" type="box" pos="-.05 2 1.25" size=".05 2 1.25"/>
          <geom name="room_1" type="box" pos="6.05 2 1.25" size=".05 2 1.25"/>
          <geom name="room_2" type="box" pos="3 -.05 1.25" size="3 .05 1.25"/>
          <geom name="room_3" type="box" pos="3 4.05 1.25" size="3 .05 1.25"/>
          <geom name="room_4" type="box" pos="2 1.5 .5" size="1 .5 .5"/>
        </worldbody><sensor><gyro/></sensor></mujoco>"""
        original = maps.model(xml, layout)
        self.assertNotEqual(original, maps.model(xml.replace('gyro', 'accelerometer'), layout))
        self.assertNotEqual(original, maps.model(xml.replace('plane"', 'plane" friction=".4"'), layout))
        for before in ['2 1.5 .5', '1 1 0.6', '-.05 2 1.25']:
            with self.assertRaises(ValueError):
                maps.model(xml.replace(before, '1 2 3'), layout)


@unittest.skipUnless(os.getenv("SOURCE") and os.getenv("AGED"), "point SOURCE and AGED to local archives")
class Archive(unittest.TestCase):
    def test_saved(self):
        summary, rows = maps.audit(Path(os.environ['SOURCE']), Path(os.environ['AGED']))
        self.assertEqual(36, len(rows))
        self.assertEqual(36, len(set(r['footprint_sha256'] for r in rows)))
        self.assertEqual(128, sum(r['boxes'] for r in rows))
        self.assertEqual([6]*6, sorted(summary['families'].values()))
        self.assertEqual(108, summary['identical_panels'])
        self.assertEqual([30, 6, 36], [v['passed'] for v in summary['runs'].values()])
        self.assertEqual([719, 133, 852], [v['accepted'] for v in summary['runs'].values()])
