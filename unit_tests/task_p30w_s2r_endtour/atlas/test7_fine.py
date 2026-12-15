import unittest
from s2r_endtour.atlas import near,Plan,augment
from s2r_endtour.atlas_fine import Fine
class Resolution(unittest.TestCase):
    def test_aperture(self):
        scene=dict(size=[10.,8.],start=[1.,4.],points=[[9.,4.],[9.,1.],[1.,7.]],
                   boxes=[[4.,0.,6.,3.29,1.],[4.,4.91,6.,8.,1.]])
        self.assertIsNone(Plan(scene).path(0,1))
        alt=Fine(scene).line(scene['start'],scene['points'][0])
        self.assertIsNotNone(alt)
        self.assertGreaterEqual(near(scene,alt),.8-1.e-9)
        other=augment(scene,[[4.1,3.,5.,6.,1.]])
        self.assertIsNone(Fine(other).line(scene['start'],scene['points'][0]))
    def test_blocked(self):
        scene=dict(size=[8.,8.],boxes=[[.8,.8,1.2,1.2,1.]])
        self.assertIsNone(Fine(scene).line([1.,1.],[5.,2.]))
        self.assertIsNone(Fine(scene).line([1.,7.],[7.,7.1+1.]))
