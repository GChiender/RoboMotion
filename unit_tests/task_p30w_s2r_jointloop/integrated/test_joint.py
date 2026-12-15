import unittest
from s2r_jointloop.fusion import Safety


class Control(unittest.TestCase):
    def setUp(self):
        self.m=Safety()
        for t in range(-1000,0,20):self.m.observe(t,(0.,0.),0.,t,t-5)
    def tick(self,t,blocked=False,d=0.,fresh=True):
        self.m.observe(t,(d,0.),0.,t,t-5)
        return self.m.sample(t,dict(fault=None if fresh else 'duplicate',block=blocked),True,t)

    def test_clearance(self):
        self.tick(0,True)
        for t in range(20,2020,20):self.assertFalse(self.tick(t))
        self.assertTrue(self.tick(2020))
    def test_bump(self):
        self.tick(0,True)
        for t in range(20,2200,20):self.assertFalse(self.tick(t,d=.0005 if t>=1420 else 0.))
        self.assertIsNone(self.m.fault)
    def test_fault(self):
        self.assertFalse(self.tick(0,fresh=False))
        self.assertFalse(self.tick(20))
        self.assertEqual(self.m.fault,'duplicate')
    def test_gpt(self):
        for t in range(0,220,20):
            self.m.observe(t,(0.,0.),0.,t,t-5)
            self.assertTrue(self.m.sample(t,dict(fault=None,block=False),True,0))
        self.m.observe(220,(0.,0.),0.,220,215)
        self.assertFalse(self.m.sample(220,dict(fault=None,block=False),True,0))
    def test_path(self):
        self.m.observe(0,(0.,0.),0.,0,-5)
        self.assertFalse(self.m.sample(0,dict(fault=None,block=False),False,0))

class Transport(unittest.TestCase):
    def test_warm(self):
        from s2r_jointloop.mission import Sensors
        from s2r_traction.halls import layouts
        import numpy as np
        from types import SimpleNamespace
        m=Safety()
        cam=Sensors(layouts()[0],'clean',2)
        cam.probe_scene=layouts()[0]
        w=SimpleNamespace(data=SimpleNamespace(qpos=np.array([1.4,1.4,.56,1,0,0,0.])),aged=([0.,0.,0.],))
        for t in range(-1000,20,20):cam.update(t,w,m,[2.,1.4],False)
        self.assertIsNone(m.fault)
        self.assertTrue(m.stop)

    def test_approach(self):
        from s2r_jointloop.mission import corridor
        from s2r_traction.halls import layouts
        self.assertTrue(corridor(layouts()[3],[2.994533,7.165137],[3.,7.2]))
        self.assertFalse(corridor(layouts()[3],[3.,7.32],[3.,7.36]))
        self.assertFalse(corridor(layouts()[3],[3.,7.165137],[3.,8.]))

    def test_distinct_pose(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import numpy as np
        from s2r_jointloop import mission as sim
        from unittest.mock import patch
        stamps={}
        update=sim.Sensors.update
        def inspect(self,t,w,*more):
            stamps[t]=w.data.qpos.copy()
            return update(self,t,w,*more)
        with TemporaryDirectory() as tmp,patch.object(sim.Sensors,'update',inspect):
            sim.trial((Path(tmp),sim.unseen()[2],'up2','sr9','clean',220))
        self.assertGreater(abs(stamps[0][0]-stamps[-20][0]),.00015)
        self.assertGreater(abs(stamps[20][0]-stamps[0][0]),.00015)
