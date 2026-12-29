import unittest
import numpy as np
from core_v01.world import World
from core_v01.controller import Controller, Q_STAND, targets


class Log(Controller):
    def __init__(self):
        super().__init__()
        self.observations = []

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        self.observations.append((omega, q))
        return targets(Q_STAND, np.full(4, len(self.observations)))


class Clocks(unittest.TestCase):
    def test_ages(self):
        ctrl = Log()
        w = World(controller=ctrl)
        samples = []
        w.contact_callback = lambda m, d: samples.append(
            (d.qvel[3:6].copy(), d.qpos[w.qi])
        )
        w.step([0] * 3)
        w.step([0] * 3)
        gyro, q = ctrl.observations[-1]
        # 0.5 ms per substep, callback index 0 = 0.5 ms.
        np.testing.assert_array_equal(gyro, samples[29][0])
        np.testing.assert_array_equal(q, samples[35][1])

    def test_delay(self):
        w = World(controller=Log(), delays_ms=[0] * 12 + [0, 1, 7, 23])
        samples = []
        w.contact_callback = lambda m, d: samples.append(w.active[12:, 1].copy())
        for i in range(3):
            w.step([0] * 3)
        for k, delay in enumerate((0, 2, 14, 46)):
            np.testing.assert_array_equal(
                np.asarray(samples)[:, k],
                np.maximum(0, (np.arange(120) - delay) // 40 + 1),
            )
        w.reset()
        self.assertEqual(len(w.pending), 0)
        self.assertTrue((w.active[12:, 1] == 0).all())
        for bad in ([0] * 15, [0] * 15 + [0.1], [41] * 16, [np.nan] * 16, [-1] * 16):
            with self.assertRaises(ValueError):
                World(delays_ms=bad)

    def test_reset(self):
        w = World()

        def run():
            for i in range(50):
                w.step([0.2, 0.1, -0.3])
            return w.data.qpos.copy()

        result = run()
        w.reset()
        np.testing.assert_array_equal(run(), result)
