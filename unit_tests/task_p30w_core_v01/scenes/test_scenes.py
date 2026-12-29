import unittest

from core_v01 import scenes


class Layouts(unittest.TestCase):
    def test_does_not_require_archive_at_runtime(self):
        from pathlib import Path
        from unittest.mock import patch
        read = Path.read_bytes

        def standalone(path):
            self.assertEqual(path.name, 'rooms.json')
            return read(path)

        with patch.object(Path, 'read_bytes', standalone):
            self.assertEqual(len(scenes.layouts()), 34)

    def test_only_console_sites(self):
        rooms = scenes.layouts()
        self.assertEqual(len(rooms), 34)
        self.assertIn("K209", rooms)
        self.assertIn("P103", rooms)
        self.assertEqual(rooms["P44"]["label"], "逆变器机房")
        self.assertEqual(rooms["P44"]["start"], [1.4, 5.4])
        self.assertEqual(len(rooms["P44"]["boxes"]), 4)


class Geometry(unittest.TestCase):
    def test_first_partition(self):
        import mujoco as mj
        from pathlib import Path

        src = Path(scenes.__file__).with_name('plant.xml').read_text()
        for site, distance, obstacle in [('P103', 1.2, 4), ('P44', 4.4, 6)]:
            room = scenes.layouts()[site]
            model = mj.MjModel.from_xml_string(scenes.room_xml(src, room))
            self.assertEqual(model.ngeom, mj.MjModel.from_xml_string(src).ngeom + 4 + len(room['boxes']))
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            self.assertAlmostEqual(scenes.scan(model, data), distance)
            recorder = scenes.Contact(model)
            recorder(model, data)
            self.assertIsNone(recorder.hit)
            data.qpos[0] = distance - 0.25
            mj.mj_forward(model, data)
            recorder(model, data)
            self.assertEqual(recorder.hit, f'room_{obstacle}')
            data.qpos[0] = 0.0
            mj.mj_forward(model, data)
            recorder(model, data)
            self.assertEqual(recorder.hit, f'room_{obstacle}')


class Stopping(unittest.TestCase):
    def test_stop_and_latch(self):
        for value in [1, .999, -1, float('nan'), float('inf')]:
            with self.subTest(value=value):
                guard = scenes.Brake()
                self.assertEqual(guard.request(0, 1.001), [.30, 0., 0.])
                self.assertEqual(guard.request(20, value), [0., 0., 0.])
                self.assertEqual(guard.request(40, 1.5), [0., 0., 0.])
                self.assertEqual(guard.stop_ms, 20)

    def test_hold_window_requires_quiet_motion(self):
        import numpy as np
        velocities = np.zeros((25, 6))
        self.assertFalse(scenes.settled(velocities[:-1]))
        self.assertTrue(scenes.settled(velocities))
        velocities[0, 5] = .051
        self.assertFalse(scenes.settled(velocities))
        velocities[0, 5] = 0
        velocities[-1, :2] = .009
        self.assertFalse(scenes.settled(velocities))


class Dynamic(unittest.TestCase):
    def test_approach_p103(self):
        import numpy as np
        row, trace = scenes.exercise('P103', scenes.layouts()['P103'], timeout_ms=5000)
        self.assertEqual(row['result'], 'stopped')
        self.assertGreater(row['progress_m'], .15)
        self.assertIsNone(row['contact'])
        stop = np.flatnonzero(trace['cmd_ms'] == row['stop_ms'])[0]
        self.assertGreater(trace['range_m'][stop-1], 1.)
        self.assertLessEqual(trace['range_m'][stop], 1.)
        self.assertEqual(len(trace['command'][stop:]), 100)
        self.assertTrue((trace['command'][stop:] == 0).all())
        self.assertTrue(scenes.settled(trace['state_vel']))
        self.assertEqual(trace['mit'].shape, (len(trace['cmd_ms']), 16, 6))

    def test_k203_margin_at_passing_corner(self):
        from unittest.mock import patch
        with patch.object(scenes, "OFFSETS", (-.39, -.26, -.13, 0., .13, .26, .39)):
            narrow, _ = scenes.exercise('K203', scenes.layouts()['K203'])
        self.assertEqual(narrow['result'], 'clearance')
        self.assertLess(narrow['circle_clearance_min_m'], 0.)
        self.assertIsNone(narrow['contact'])
        row, _ = scenes.exercise('K203', scenes.layouts()['K203'])
        self.assertGreater(row['circle_clearance_min_m'], 0.)
        self.assertEqual(row['result'], 'stopped')
        self.assertLess(row['stop_ms'], narrow['stop_ms'])
        print('K203 clearance m, narrow and wide', narrow['circle_clearance_min_m'],
              row['circle_clearance_min_m'])

    def test_collision_if_no_stop(self):
        from unittest.mock import patch
        with patch.object(scenes.Brake, 'request', return_value=[.3, 0., 0.]):
            row, _ = scenes.exercise('P103', scenes.layouts()['P103'], timeout_ms=5000)
        self.assertEqual(row['result'], 'collision')
        self.assertEqual(row['contact'], 'room_4')
        print('simulated negative control', row)
