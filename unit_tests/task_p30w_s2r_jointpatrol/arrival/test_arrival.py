import math
import unittest
import numpy as np
from s2r_jointpatrol import arrival as a

class Geometry(unittest.TestCase):
    def test_heading_frame_and_wrap(self):
        along,side,deg=a.local([1,1,math.pi/2-.1],[1.02,1.05,math.pi/2])
        self.assertAlmostEqual(along,50)
        self.assertAlmostEqual(side,-20)
        self.assertAlmostEqual(deg,math.degrees(.1))
        self.assertAlmostEqual(a.local([0,0,math.pi-.1],[0,0,-math.pi+.1])[2],math.degrees(.2))
        with self.assertRaises(ValueError):a.local([0,np.nan,0],[1,1,1])

    def test_restart_is_not_first_goal(self):
        goal=[1,0,0]
        rows=[dict(goal=[.1,.2,0],ms=3000),dict(goal=goal,ms=6000)]
        self.assertEqual(a.arrival_frame(rows,goal),1)
        self.assertIsNone(a.arrival_frame(rows[:1],goal))
        with self.assertRaises(ValueError):a.arrival_frame(rows+rows,goal)

    def test_only_terminal_window(self):
        v=np.zeros((24,3));v[1:5,0]=1.;v[9:14,0]=1.
        cmd=v.copy();cmd[14:17,0]=.01
        self.assertEqual(a.terminal(v,cmd,22),(9,14,17))
        with self.assertRaises(ValueError):a.terminal(v,cmd,15)
        with self.assertRaises(ValueError):a.terminal(v,cmd,24)


class Replay(unittest.TestCase):
    def test_bound_not_raw_distance(self):
        self.assertEqual(a.cause(.076,.0041,1.,.5),'position_pad')
        self.assertEqual(a.cause(.081,.0041,1.,.5),'position')
        self.assertEqual(a.cause(.076,.004,4.5,.5),'ok')
        self.assertEqual(a.cause(.05,.004,4.6,.5),'heading_pad')
        with self.assertRaises(ValueError):a.cause(float('nan'),.1,.2,.3)

    def test_steer_short_only(self):
        raw=[.15,0.,-.23]
        for x in (-.061,.061):
            u=a.shadow([.26,-x,0],[.30,0,0],[0,0],raw)
            self.assertAlmostEqual(u[1],math.copysign(.115*.016/.12,x))
            self.assertEqual([u[0],u[2]],[raw[0],raw[2]])
        for side,goal,forward in ((.045,.30,.1),(.061,.48,.1),(.08,.30,0)):
            u=[forward,0.,.02]
            self.assertEqual(a.shadow([goal-.04,-side,0],[goal,0,0],[0,0],u),u)

    def test_project_executes_heading(self):
        v=np.array([[.1,0,0],[.1,.05,0]])
        self.assertAlmostEqual(a.project(v,np.array([math.pi/2,0]),0),3.)
        with self.assertRaises(ValueError):a.project(v,np.zeros(4),0)


class MatchedSpatialSection(unittest.TestCase):
    def test_first_crossing_is_bracketed_and_interpolated(self):
        history=np.array([[0.,.04,0],[.12,.03,0],[.16,.02,0],[.08,.01,0]])
        t,side=a.section(history,[.15,0,0],0,3,10.)
        self.assertAlmostEqual(t,30.)
        self.assertAlmostEqual(side,-25.)
        with self.assertRaises(ValueError):a.section(history,[.25,0,0],0,3,10.)

    def test_second_goal_axis(self):
        history=np.array([[.11,0.,0],[.14,.10,0],[.12,.12,0]])
        t,side=a.section(history,[.05,.10,math.pi/2],0,2,20.)
        self.assertAlmostEqual(t,16.)
        self.assertAlmostEqual(side,84.)
