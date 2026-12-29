import unittest
import numpy as np
import restart_map as r


class Restart(unittest.TestCase):
    def test_command_filter_delay(self):
        z, split, off = r.shaped(1.3, -1, 250, 150, 75)
        self.assertEqual(split - 250, 93)
        self.assertEqual(off - split, 168)
        self.assertTrue((z[split - 75 : split] == 0).all())
        self.assertGreater(z[split - 76], 0.0)
        self.assertAlmostEqual(z[split], -0.013)
        self.assertEqual(len(z) - off, 75)

    def test_fixed_wait_state_invariance(self):
        world = r.warm(r.settling.Controller)
        for v in [1.3] * 151 + [0.0] * 74:
            world.step((0.0, 0.0, v))
        branch = r.fork(world, "forget")
        self.assertNotEqual(world.controller.direction, 0)
        self.assertEqual(branch.controller.direction, 0)
        for name in ["qpos", "qvel", "qacc_warmstart", "ctrl"]:
            np.testing.assert_array_equal(
                getattr(world.data, name), getattr(branch.data, name)
            )
        np.testing.assert_array_equal(world.active, branch.active)
        branch.step((0.0, 0.0, 1.3))
        self.assertNotEqual(world.data.time, branch.data.time)

    def test_original_counterexample(self):
        m, rows, traces = r.phase_job((1.3, 1, 151))
        self.assertEqual(m["mit_first_change_ms_74"], 480)
        self.assertEqual(traces.shape, (5, 225))
        self.assertAlmostEqual(m["observed_final_deg"], 6.75471647926, places=8)
        self.assertAlmostEqual(
            m["observed_final_deg"],
            m["wait_if_clear_final_deg"] + m["clear_at_74_final_deg"],
        )
        self.assertAlmostEqual(
            m["observed_final_deg"],
            m["observed_at_release_deg"] + m["observed_tail_deg"],
        )
        self.assertTrue(all(q["stop_ok"] for q in rows))
