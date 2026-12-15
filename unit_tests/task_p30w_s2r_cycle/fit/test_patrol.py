import unittest
import numpy as np
from s2r_cycle import rooms
from patrol30 import coupled
from patrol30.scenes import scenes
from s2r_cycle.cycle import plant
from patrol30.body import PatrolModes,step,install


class Adapter(unittest.TestCase):
    def test_delayed_input_and_integration(self):
        s=scenes()[0]
        robot,_=install(s)
        robot.actor=PatrolModes(robot)
        self.assertTrue(callable(rooms.integrate))
        check=plant((4,10,0,.59,1.))
        check.actor=PatrolModes(check)
        check.model,check.data=install(s)[0].model,None
        import mujoco
        check.data=mujoco.MjData(check.model)
        check.reset()
        check.data.qpos[:2]=s['start']
        mujoco.mj_forward(check.model,check.data)
        for i in range(90):
            command=[.16 if i>=80 else 0.,0.,0.]
            mit,hit=rooms.integrate(robot,command)
            self.assertIsNone(hit)
            check.step(command)
            np.testing.assert_array_equal(mit,check.previous)
            np.testing.assert_array_equal(robot.data.qpos,check.data.qpos)
    def test_wall(self):
        robot,_=install(scenes()[0])
        robot.actor=PatrolModes(robot)
        robot.data.qpos[0]=.01
        self.assertTrue(callable(rooms.integrate))
        _,hit=rooms.integrate(robot,[0.,0.,0.])
        self.assertIn('room_',hit)
    def test_restore(self):
        self.assertTrue(callable(rooms.using_ages))
        with self.assertRaises(ValueError):
            with rooms.using_ages():
                self.assertIs(coupled.step,rooms.integrate)
                raise ValueError()
        self.assertIs(coupled.step,step)
