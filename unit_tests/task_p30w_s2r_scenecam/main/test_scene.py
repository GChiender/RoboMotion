import unittest,math
from s2r_scenecam import scene
from s2r_jointloop.sight import interpret

ROOM=dict(size=[12,8],boxes=[[3.,3.,3.4,5.,1.8]])
Q=(5.,4.,.75,1.,0.,0.,0.)
class Scene(unittest.TestCase):
    def test_both_cameras_move(self):
        for cam in (0,1):
            a=scene.render(ROOM,Q,cam)
            self.assertEqual(a.size,(96,54))
            for b in ((6.,4.,*Q[2:]),(5.,4.,.85,*Q[3:]),(*Q[:3],math.cos(.05),0.,math.sin(.05),0.)):
                self.assertNotEqual(a.tobytes(),scene.render(ROOM,b,cam).tobytes())
    def test_behind_the_cabinet(self):
        self.assertEqual(interpret(scene.render(ROOM,Q,1,(2.,4.))),0)
        self.assertEqual(interpret(scene.render(ROOM,Q,1,(4.,4.))),1)
        self.assertEqual(interpret(scene.render(ROOM,Q,0,(4.,4.))),0)
        self.assertEqual(interpret(scene.render(ROOM,Q,0,(6.,4.))),1)
    def test_bad_pose(self):
        for bad in [(*Q[:3],0,0,0,0),(math.nan,*Q[1:]),(1,2)]:
            with self.assertRaises(ValueError):scene.render(ROOM,bad,1)
