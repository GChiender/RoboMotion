import unittest
import mujoco as mj
import numpy as np
from patrol30 import body

FIXTURE=dict(id='test',name='试验',size=[8.,8.],boxes=[[3.,2.,5.,4.,1.]],start=[1.5,1.5],points=[[2.,6.]])
class Rooms(unittest.TestCase):
    def test_obstacle(self):
        w,_=body.install(FIXTURE)
        self.assertEqual(w.model.ngeom,36+4+1)
        self.assertEqual(w.model.opt.timestep,.0005)
        self.assertEqual(len(w.qi),16)
        self.assertEqual(body.wall(w.data,w.model),None)
        w.data.qpos[:3]=[3.,3.,.55]
        mj.mj_forward(w.model,w.data)
        self.assertEqual(body.wall(w.data,w.model),'room_4')
    def test_invalid(self):
        for x in [[1,1,2,2,0],[-1,1,2,2,1],[3,1,2,2,1],[1,1,2,2,np.nan]]:
            with self.assertRaises(ValueError):
                body.install(dict(FIXTURE,boxes=[x]))
    def test_translation(self):
        w,_=body.install(FIXTURE)
        a=body.PatrolModes(w)
        x=w.data
        def get(v):
            a.reset()
            return a.step(x.qvel[3:6],w.gravity(),x.qpos[w.qi],x.qvel[w.vi],v)
        self.assertGreater(np.max(abs(get([0.,0.,.4])-get([.2,0.,.4]))),.01)
    def test_step(self):
        a,_=body.install(FIXTURE); b,_=body.install(FIXTURE)
        a.actor=body.PatrolModes(a); b.actor=body.PatrolModes(b)
        for cmd in [[0.,0.,0.]]*10+[[.2,0.,.4]]*10:
            a.step(cmd)
            _,hit=body.step(b,cmd)
            self.assertIsNone(hit)
            np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
            np.testing.assert_array_equal(a.data.qvel,b.data.qvel)
    def test_schedule(self):
        room=dict(FIXTURE,start=[1.4,1.4],points=[[1.4,5.],[5.,6.],[6.,5.]])
        fn=getattr(body,'circuit',lambda r:([],[]))
        route,stops=fn(room)
        self.assertEqual(len(stops),4)
        self.assertEqual([list(route[i]) for i in stops],[*room['points'],room['start']])
    def test_blocked(self):
        room=dict(FIXTURE,start=[2.,3.],points=[[6.,3.]])
        meta,arr,_=body.rollout(room,[room['start'],room['points'][0]])
        self.assertEqual(meta['collision'],'room_4')
        self.assertEqual(meta['status'],'collision')
        self.assertEqual(meta['stops'],[])
        self.assertLess(arr['xyz'][-1,0],3.)
    def test_arrival(self):
        room=dict(FIXTURE,points=[[2.5,1.5]])
        meta,arr,_=body.rollout(room,[room['start'],room['points'][0]],
                                **({'precision':True} if hasattr(body,'precision_command') else {}))
        self.assertLessEqual(meta['final_error_m'],.08)
    def test_cross_track(self):
        q=np.array([1.,1.08,.5,1.,0.,0.,0.])
        a,b=np.array([.5,1.]),np.array([1.25,1.])
        v,_=body.precision_command(q,a,b,**({'lateral':True} if 'lateral' in body.precision_command.__code__.co_varnames else {}))
        self.assertLess(v[1],0.)
