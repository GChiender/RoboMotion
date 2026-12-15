from unittest import TestCase
from s2r_sentinel import track as t

class Cases(TestCase):
    c=dict(anchor=[1.,3.,0.],distance=1.4,start=3000,side=1,kind='sudden',target=True,lead=1400)
    scene=dict(size=[9,8],boxes=[])
    def test_early(self):
        self.assertIsNone(t.cross(self.c,True,1599.5))
        self.assertIsNone(t.cross(self.c,None,2800))
        self.assertEqual(t.cross(self.c,True,1600),(2.4,.8799999999999999))
        for i in range(3000,7300):
            self.assertEqual(t.cross(self.c,True,i),t.original(self.c,True,i))

    def test_reverse(self):
        self.assertIsNotNone(t.cross(dict(self.c,side=-1),True,2000))
        self.assertAlmostEqual(t.cross(dict(self.c,side=-1),True,2000)[1],4.72)
        self.assertIsNone(t.cross(dict(self.c,target=False),True,2000))

    def test_space(self):
        self.assertEqual(t.cap(self.scene,self.c),2000)
        self.assertEqual(t.cap(self.scene,dict(self.c,anchor=[1.,.86,0.])),0)
        self.assertEqual(t.cap(dict(self.scene,boxes=[[2.,0.,3.,1.0,1]]),self.c),1140)

    def test_sight(self):
        q=(1.,3.,0.)
        for mode in ('native','wide','screen'):
            self.assertTrue(t.observed(self.scene,q,mode,q,None))
            self.assertFalse(t.observed(self.scene,q,mode,q,(1.5,3.)))
        self.assertTrue(t.observed(self.scene,q,'native',q,(2.,4.9)))
        self.assertFalse(t.observed(self.scene,q,'wide',q,(2.,4.9)))
        self.assertTrue(t.observed(self.scene,q,'screen',q,(2.,4.9)))
        self.assertTrue(t.observed(dict(self.scene,boxes=[[1.5,3.,1.6,5.,1]]),q,'wide',q,(2.,4.9)))
        self.assertTrue(t.observed(self.scene,q,'wide',q,(1.,6.401)))
        self.assertFalse(t.observed(self.scene,q,'wide',q,(1.,6.40)))
