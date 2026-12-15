import unittest
from s2r_jointloop import sight
from s2r_passage import occlude as o

pose=(0.,0.,0.)
target=(2.,0.)
wall=[(.6,-.45,.8,.45,2.)]

class Occlusion(unittest.TestCase):
    def test_full(self):
        self.assertEqual(sight.interpret(sight.image(pose,target,0,False)),1)
        self.assertEqual(sight.interpret(o.image(wall,pose,target,0,False)),0)

    def test_partial(self):
        baseline=sight.image(pose,target,0,False)
        observed=o.image([(.6,0.,.8,.45,2.)],pose,target,0,False)
        background=sight.image(pose,None,0,False)
        self.assertEqual(observed.crop((0,0,48,54)).tobytes(),background.crop((0,0,48,54)).tobytes())
        self.assertEqual(observed.crop((48,0,96,54)).tobytes(),baseline.crop((48,0,96,54)).tobytes())
        self.assertEqual(sight.interpret(observed),1)

    def test_rear(self):
        scene=[(-.8,0.,-.6,.45,2.)]
        baseline=sight.image(pose,(-2.,0.),1,False)
        observed=o.image(scene,pose,(-2.,0.),1,False)
        self.assertEqual(observed.crop((0,0,48,54)).tobytes(),baseline.crop((0,0,48,54)).tobytes())
        self.assertEqual(observed.crop((48,0,96,54)).tobytes(),
                         sight.image(pose,None,1,False).crop((48,0,96,54)).tobytes())

    def test_body_origin(self):
        near=[(.1,-.5,.2,.5,2.)]
        self.assertFalse(o.visible(near,pose,target))
        self.assertEqual(o.image(near,pose,target,0,False).tobytes(),sight.image(pose,target,0,False).tobytes())
        self.assertTrue(o.visible(wall,pose,(-2.,0.)))
        self.assertFalse(o.visible([],pose,None))
        self.assertFalse(o.visible([],pose,(float('nan'),0.)))

    def test_touch(self):
        self.assertFalse(o.visible(wall,pose,(.6,0.)))
        self.assertTrue(o.visible(wall,pose,(.6-1e-7,0.)))
        self.assertFalse(o.visible(wall,(.6,1.,0.),(.6,-1.)))
        self.assertFalse(o.visible(wall,(.1,.45,0.),(2.,.45)))
        self.assertTrue(o.visible(wall,(.1,.4500001,0.),(2.,.4500001)))

    def test_depth(self):
        self.assertFalse(o.visible(wall,pose,target))
        behind=[(2.1,-.5,2.2,.5,2.)]
        self.assertTrue(o.visible(behind,pose,target))
        for cam in (0,1):
            for boxes,p,dark in ((wall,None,False),(wall,target,True),([],target,False),
                                 (behind,target,False),(wall,(.3999,.0),False)):
                self.assertEqual(o.image(boxes,pose,p,cam,dark).tobytes(),sight.image(pose,p,cam,dark).tobytes())

    def test_mask_does_not_change_original(self):
        from unittest.mock import patch
        from functools import partial
        with patch.object(sight,'image',partial(o.image,wall)):
            self.assertEqual(sight.interpret(sight.image(pose,target,0,False)),0)
        self.assertEqual(sight.interpret(sight.image(pose,target,0,False)),1)

    def test_threshold(self):
        # Exactly one red column survives. Its eight pixels cannot pass a nine-pixel threshold.
        goal=(2.3,0.)
        screen=[(.8,-1.,.81,-.017,2.),(.8,0.,.81,1.,2.)]
        frame=o.image(screen,pose,goal,0,False)
        self.assertEqual(frame.getchannel('R').histogram()[214],8)
        self.assertEqual(sight.interpret(frame),0)
        self.assertEqual(sight.interpret(o.image(screen,pose,(1.8,0.),0,False)),1)

    def test_oblique(self):
        import math
        heading=math.pi/4
        self.assertEqual(sight.interpret(o.image([(.7,.7,1.3,1.3,1.)],
                   (0.,0.,heading),(2.,2.),0,False)),0)
        self.assertEqual(sight.interpret(o.image([(.7,.7,1.3,1.3,1.)],
                   (0.,0.,heading+math.pi),(2.,2.),1,False)),0)
