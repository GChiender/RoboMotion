import unittest
import numpy as np
import contact_diag as cd


class Contact(unittest.TestCase):
    def test_rotated_frame_has_positive_vertical_load(self):
        frame = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.0]])
        load = np.array([20.0, -2.0, 3.0, 0, 0, 0])
        force = cd.world_force(frame, load, 1)
        np.testing.assert_array_equal(force, [-3, -2, 20])
        np.testing.assert_array_equal(cd.world_force(frame, load, -1), -force)

    def test_static_contact_and_momentum(self):
        from restart_map import warm
        from core_v03.idle import Controller

        w = warm(Controller)
        obj = cd.Interval(w, 0.7)
        v = w.data.qvel.copy()

        def spy(m, d):
            obj.add(m, d, v)
            v[:] = d.qvel

        w.contact_callback = spy
        w.step((0.0, 0.0, 0.0), "stand")
        d, rows, arr = obj.finish(w)
        self.assertEqual(arr.shape, (40, 4, len(cd.FIELDS)))
        self.assertLess(d["peak_force_N"], 1e-8)
        self.assertLess(d["peak_moment_Nm"], 1e-8)
        self.assertLess(abs(d["dL_residual_Nms"]), 1e-6)
        self.assertLess(abs(d["total_Ns"] - obj.mass * 9.81 * 0.020), 0.001)
        self.assertEqual(d["min_support"], 4)
        self.assertAlmostEqual(rows[-1]["support_s"], 0.08)

    def test_effective_friction(self):
        from core_v01.world import World

        for f in [0.5, 0.7, 0.9]:
            w = cd.physical(World(), f)
            w.step((0.0, 0.0, 0.0))
            self.assertGreater(w.data.ncon, 0)
            self.assertTrue(all(c.friction[0] == f for c in w.data.contact))
        with self.assertRaises(ValueError):
            cd.physical(World(), 0.6)

    def test_reject_nonphysical_body(self):
        from core_v01.world import World

        w = World()
        w.step((0.0, 0.0, 0.0))
        a = cd.Interval(w, 0.7)
        a.ids.clear()
        with self.assertRaisesRegex(ValueError, "unexpected support"):
            a.add(w.model, w.data, w.data.qvel.copy())
