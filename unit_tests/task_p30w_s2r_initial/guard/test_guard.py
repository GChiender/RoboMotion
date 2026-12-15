import unittest,math
import numpy as np
import mujoco as mj
from s2r_initial import guard as g

class Design(unittest.TestCase):
    def test_scenes(self):
        jobs=g.matrix()
        self.assertEqual(len(jobs),224)
        self.assertEqual(len({j['name'] for j in jobs}),224)
        self.assertEqual(sum(j['kind']=='uturn' for j in jobs),112)
        for j in jobs[::28]:
            _,tasks=g.route(j['scene'])
            self.assertAlmostEqual(math.degrees(tasks[0][2]),j['heading'])
            self.assertGreater(math.dist(tasks[0][1],j['scene']['start']),1.)
    def test_load(self):
        model=mj.MjModel.from_xml_string('<mujoco><worldbody><body name="base_link"><freejoint/><geom type="sphere" size=".1" mass="10"/></body></worldbody></mujoco>')
        data=mj.MjData(model)
        data.qpos[2]=.7
        before=model.body_inertia[1].copy()
        g.payload(model,data,4.)
        self.assertAlmostEqual(model.body_mass[1],14.)
        self.assertAlmostEqual(model.body_subtreemass[0],14.)
        np.testing.assert_allclose(model.body_inertia[1]-before,4.*.4*.12**2)
        self.assertAlmostEqual(data.qpos[2],.7)
    def test_affected_time(self):
        demand=g.pulse('triple','uturn',1600)
        self.assertNotEqual(demand[1],0.)
        self.assertNotEqual(demand[5],0.)
        self.assertFalse(np.any(g.pulse('triple','uturn',1700)))
        self.assertFalse(np.any(g.pulse('triple','uturn',-200)))
        self.assertFalse(np.any(g.pulse('base','uturn',1600)))
        self.assertTrue(g.pulse('triple','uturn',2840)[1]*demand[1]<0)
    def test_sensor(self):
        self.assertEqual(g.noise('jitter',-20),(0.,0.,0.))
        self.assertEqual(g.noise('base',2200),(0.,0.,0.))
        self.assertGreater(max(abs(g.noise('jitter',t)[0]) for t in range(2200,2401,20)),.00015)
        self.assertEqual(g.noise('jitter',2200),g.noise('jitter',2200))
