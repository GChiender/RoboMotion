import unittest
import mujoco as mj
import numpy as np
from core_v01.world import World
from physics_grid import refine, grid, trial, check_row


class InnerClock(unittest.TestCase):
    def test_steps_hold_mit_clock_and_restore(self):
        origin = mj.mj_step
        a, b = World(), World()
        with refine(4) as info:
            a.step((0.0, 0.0, 0.0), "stand")
            self.assertEqual(info["calls"], 40)
            self.assertEqual(info["inner"], 160)
            self.assertEqual(a.model.opt.timestep, 0.0005)
        self.assertIs(origin, mj.mj_step)
        self.assertAlmostEqual(a.data.time, 0.02, places=12)
        b.step((0.0, 0.0, 0.0), "stand")
        np.testing.assert_array_equal(a.mit, b.mit)
        self.assertEqual(a.tick, b.tick)
        self.assertFalse(np.array_equal(a.data.qpos, b.data.qpos))

    def test_no_unregistered_resolutions_or_sticky_patch(self):
        fn = mj.mj_step
        for value in [True, 0, 3, 16]:
            with self.assertRaises(ValueError):
                with refine(value):
                    pass
        world = World()
        world.model.geom_solref[0, 0] = 0.0009
        with self.assertRaises(ValueError):
            with refine(2):
                world.step((0.0, 0.0, 0.0), "stand")
        self.assertIs(mj.mj_step, fn)
        self.assertEqual(world.model.opt.timestep, 0.0005)

    def test_grid_and_identity(self):
        jobs = grid()
        self.assertEqual(len(set(jobs)), 12000)
        self.assertEqual(len(jobs), 12000)
        self.assertEqual(sum(i[0] == 8 for i in jobs), 1200)
        key = (1, 40, "nominal", "0.7")
        a = trial(key)
        self.assertEqual(a["physical_sha"], a["old_sha"])
        self.assertEqual(a["issue"], 0)
        self.assertEqual(a["inner"], a["calls"])
        self.assertEqual(a["outside"], 1)
        check_row(a, key)
        for field, v in [
            ("factor", 2),
            ("goal", 0),
            ("physical_sha", "b" * 64),
            ("calls", 40),
            ("outside", 0),
            ("error", 0),
        ]:
            with self.assertRaises(ValueError):
                check_row(dict(a, **{field: v}), key)
