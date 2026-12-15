from unittest import TestCase
from s2r_detour import approach as a
from s2r_impact import sector


class Extension(TestCase):
    c=dict(anchor=[0.,0.,0.],target=True,side=1,distance=.65,start=0,kind='sudden')
    def test_two_visits(self):
        for t,y in [(-900,-1.62),(-1,-.721),(0,-.72),(1640,1.62),(2539,.721),(2540,.72)]:
            self.assertEqual(a.cross(self.c,True,t),(.65,y))
        for t in [-901,1440,1639,3980]:
            self.assertIsNone(a.cross(self.c,True,t))
        self.assertIsNone(a.cross(self.c,None,0))
        self.assertIsNone(a.cross(dict(self.c,target=False),True,1640))
    def test_preserves(self):
        for t in list(range(1440))+list(range(2540,3980)):
            self.assertEqual(a.cross(self.c,True,t),a.original(self.c,True,t))
    def test_synthetic_veto(self):
        pose=[0,0,0]
        self.assertTrue(a.wide(pose,None))
        self.assertFalse(a.wide(pose,[.3,1.6]))
        for i in range(-8,25):
            for j in range(-18,19):
                p=i*.1,j*.1
                if not sector.visible(pose,p):self.assertFalse(a.wide(pose,p))
