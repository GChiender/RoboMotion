import unittest
import numpy as np
from s2r_scenecam import scene as original
from s2r_lighting import scene
from s2r_jointloop.sight import interpret

M=dict(size=[12.,8.],boxes=[[3.,3.,3.4,5.,1.8]])
Q=(5.,4.,.75,1.,0.,0.,0.)
class Illumination(unittest.TestCase):
    def test_light_has_spatial_variation(self):
        a=np.asarray(scene.render(M,Q,0,(6.,4.)))
        b=np.asarray(original.render(M,Q,0,(6.,4.)))
        self.assertGreater(len(np.unique(a.reshape(-1,3),axis=0)),len(np.unique(b.reshape(-1,3),axis=0)))
    def test_cabinet_occludes_in_lit_room(self):
        self.assertEqual(interpret(scene.render(M,Q,1,(2.,4.))),0)
        self.assertEqual(interpret(scene.render(M,Q,1,(4.,4.))),1)
        self.assertEqual(interpret(scene.render(M,Q,0,(6.,4.))),1)
    def test_repeat(self):
        a=scene.render(M,Q,1)
        self.assertEqual(a.tobytes(),scene.render(M,Q,1).tobytes())
        self.assertNotEqual(a.tobytes(),scene.render(M,Q,0).tobytes())
    def test_legacy_pixels(self):
        for lens in (0,1):
            for point in [None,(2.,4.),(6.,4.)]:
                np.testing.assert_array_equal(scene.Room(M,0).frame(Q,lens,point),original.Room(M).frame(Q,lens,point))
    def test_reject_invalid_light(self):
        for v in (np.nan,-1,np.inf):
            with self.assertRaises(ValueError):scene.Room(M,v)
