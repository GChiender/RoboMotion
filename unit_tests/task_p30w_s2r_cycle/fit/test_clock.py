import unittest
import numpy as np
from s2r_cycle import cycle as c
from s2r.native import world, record
class Timing(unittest.TestCase):
    def test_no_retiming(self):
        w = c.plant((0,0,0,.59,1.))
        old = world()
        for i in range(40):
            cmd=[0.,0.,1.2 if i<30 else 0.]
            w.step(cmd)
            old.step(cmd)
            np.testing.assert_allclose(record(w),record(old),atol=1e-12,rtol=0)
    def test_sensor_clock(self):
        w=c.plant((4,10,6,.59,1.))
        w.step([0,0,1.])
        from copy import deepcopy
        import mujoco as mj
        d=deepcopy(w.data)
        w.step([0,0,1.])
        self.assertAlmostEqual(w.data.time-d.time,.02)
        for i in range(36):
            d.ctrl[:]=w.last_tau[i]
            mj.mj_step(w.model,d)
            if i==29:np.testing.assert_array_equal(w.buffer[0],d.qvel[3:6])
        np.testing.assert_array_equal(w.buffer[2],d.qpos[w.qi])
        np.testing.assert_array_equal(w.buffer[3],d.qvel[w.vi])
    def test_bad_latency(self):
        for obs in [(-1,2,3,.59,1.),(0,40,0,.59,1.),(0,0,33,.59,1.)]:
            with self.assertRaises(ValueError):c.plant(obs)
    def test_selection(self):
        values=[dict(stable=False,comparison=1),dict(stable=True,comparison=3),dict(stable=True,comparison=2)]
        self.assertEqual(c.choose(values),values[-1])
        with self.assertRaises(ValueError):c.choose(values[:1])
