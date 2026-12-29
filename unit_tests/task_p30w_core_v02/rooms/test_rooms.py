"""Offline scene matrix and adversarial controls."""
import unittest

from core_v01 import scenes
from core_v02 import rooms


class Matrix(unittest.TestCase):
    def test_each_layout_has_ten_independent_cases(self):
        pairs = list(rooms.cases())
        self.assertEqual(len(pairs), 340)
        expected = {'stand', 'posture', 'forward', 'back', 'left', 'right',
                    'ccw', 'cw', 'arc-left', 'arc-right'}
        self.assertEqual(set(pairs),
                         {(site, name) for site in scenes.layouts() for name in expected})


class Proximity(unittest.TestCase):
    def test_scan_tracks_motion_direction(self):
        from core_v01.world import World
        room = dict(start=[1., 2.], size=[5., 5.], boxes=[])
        w = World(xml_transform=lambda xml: scenes.room_xml(xml, room))
        for action, distance in [('forward', 4.), ('back', 1.), ('left', 3.),
                                 ('right', 2.), ('arc-right', 4.)]:
            with self.subTest(action=action):
                self.assertAlmostEqual(rooms.distance(w, action), distance)

    def test_ideal_sensor_and_time_boundary(self):
        self.assertEqual(rooms.request('back', 0, .851), ((-.4, 0., 0.), 'walk', ''))
        for r, reason in [(.85, 'range'), (.849, 'range'), (0., 'fault'),
                          (-1., 'fault'), (float('nan'), 'fault'), (float('inf'), 'fault')]:
            self.assertEqual(rooms.request('left', 12, r), ((0., 0., 0.), 'stand', reason))
        self.assertEqual(rooms.request('cw', 149, None), ((0., 0., -.36), 'walk', ''))
        self.assertEqual(rooms.request('cw', 150, None), ((0., 0., 0.), 'stand', 'time'))


class Motion(unittest.TestCase):
    def test_progress_requires_real_motion(self):
        for name in ['forward', 'back', 'left', 'right', 'cw', 'ccw', 'arc-left', 'arc-right']:
            with self.subTest(name=name):
                self.assertFalse(rooms.progressed(name, 0, .01, .01, .01, .57, .57, .57))
                self.assertFalse(rooms.progressed(name, 3000, .01, .01, .01, .57, .57, .57))
        # Arc requires actual yaw AND forward travel AND curvature on the requested side.
        for d in [(0., 0., 1.), (.9, .6, 0.), (.9, -.6, 1.)]:
            self.assertFalse(rooms.progressed("arc-left", 3000, *d, .57, .55, .57))
        self.assertFalse(rooms.progressed('posture', 18000, 0., 0., 0., .57, .57, .57))
        self.assertFalse(rooms.progressed('posture', 18000, 0., 0., 0., .57, .17, .17))
        self.assertTrue(rooms.progressed('posture', 18000, 0., 0., 0., .57, .17, .57))


class Dynamic(unittest.TestCase):
    def test_back_stops_at_near_wall(self):
        import numpy as np
        row, a = rooms.exercise("P144", scenes.layouts()["P144"], "back")
        self.assertLess(np.min(a["command"][:, 0]), 0.)
        self.assertEqual(row["result"], "stopped")
        self.assertLess(row["dx_m"], -.1)
        self.assertEqual(row["reason"], "range")
        i = np.flatnonzero(a["cmd_ms"] == row["stop_ms"])[0]
        self.assertGreater(a["range_m"][i-1], .85)
        self.assertLessEqual(a["range_m"][i], .85)
        self.assertTrue((a["command"][i:] == 0).all())
        self.assertEqual(len(a["command"][i:]), 100)
        self.assertTrue(scenes.settled(a["state_vel"]))

    def test_p103_no_brake_control_hits_partition(self):
        from unittest.mock import patch
        with patch.object(rooms, 'distance', return_value=10.):
            row, _ = rooms.exercise('P103', scenes.layouts()['P103'], 'forward')
        self.assertEqual(row["result"], "collision")
        self.assertEqual(row["contact"], "room_4")
        self.assertLess(row["contact_ms"], 3000.)

    def test_refused_motion_and_fault_are_not_passes(self):
        from core_v01.controller import Controller
        from unittest.mock import patch

        class Inert(Controller):
            def step(self, omega, gravity, q, dq, command, mode):
                return super().step(omega, gravity, q, dq, [0., 0., 0.], "stand")

        room = scenes.layouts()['P103']
        row, _ = rooms.exercise('P103', room, 'left', Inert())
        self.assertEqual(row["result"], "no_progress")
        with patch.object(rooms, 'distance', return_value=float('nan')):
            row, a = rooms.exercise('P103', room, 'right')
            self.assertEqual(row['result'], 'sensor_fault')
            self.assertFalse(a['command'].any())
        with patch.object(rooms, 'distance', return_value=.8):
            row, a = rooms.exercise('P103', room, 'back')
            self.assertEqual(row['result'], 'no_progress')
            self.assertFalse(a['command'].any())
