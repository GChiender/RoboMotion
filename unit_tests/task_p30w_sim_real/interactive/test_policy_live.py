import unittest

import numpy as np
from policy_live import World, demo, dyn


class PolicyLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w=World()

    def setUp(self):
        self.w.reset()

    def test_names_and_initial_state(self):
        w=self.w
        self.assertNotEqual(tuple(w.actor.names),tuple(dyn.JOINTS))
        for j,n in enumerate(w.actor.names):
            self.assertEqual(w.data.joint(n).qpos[0],w.actor.q0[j])
            self.assertEqual(w.model.actuator(w.ai[j]).name,'motor_'+n)
            self.assertEqual(w.limit[j],w.robot.limits[dyn.JOINTS.index(n)])
            self.assertEqual(w.delay[j],8 if n.endswith('_hip_joint') else 0)
        np.testing.assert_allclose(w.gravity(),[0.,0.,-1.])
        self.assertGreater(w.data.qpos[2],.15)

    def test_reset_and_repeat(self):
        w=self.w
        paths=[]
        for _ in range(2):
            w.reset()
            for i in range(10):
                w.step([.2,0,0])
            self.assertAlmostEqual(w.data.time,.2,places=10)
            self.assertEqual(w.steps,10)
            self.assertTrue((np.abs(w.data.ctrl[w.ai])<=w.limit).all())
            paths.append(w.data.qpos.copy())
        np.testing.assert_allclose(paths[0],paths[1],atol=1e-10,rtol=0)

    def test_commands_change_future_sim_state(self):
        w=self.w
        for i in range(50):
            w.step([.3,0,0])
        x=w.data.qpos.copy()
        w.reset()
        for i in range(50):
            w.step([0,0,0])
        self.assertGreater(np.linalg.norm(x-w.data.qpos),.01)
        self.assertGreater(x[0]-w.data.qpos[0],.03)

    def test_finite_bounded_demo(self):
        cmds=np.array([demo(t) for t in np.arange(0,30,.02)])
        self.assertEqual(cmds.shape,(1500,3))
        self.assertTrue(np.isfinite(cmds).all())
        self.assertTrue(np.max(np.abs(cmds))<=.5)
        self.assertGreater(np.max(cmds[:,0]),.1)

    def test_six_manual_directions(self):
        from policy_live import KEYS
        w=self.w
        for key,cmd in KEYS.items():
            with self.subTest(key=chr(key)):
                w.reset()
                for _ in range(125):
                    w.step(cmd)
                x,y=w.data.qpos[:2]
                yaw_rate=w.data.qvel[5]
                self.assertGreater(np.dot(cmd,[x,y,yaw_rate]),.01)
                self.assertLess(w.gravity()[2],-.5)
