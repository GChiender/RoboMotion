from s2r_contactfit.vision import Low, MS
import unittest
import numpy as np


class LowRate(unittest.TestCase):
    def test_half_second(self):
        op=Low()
        results=[op.step([i*100*MS]*2,[(i+1)*100*MS]*2,[.05,-.05],True) for i in range(6)]
        self.assertEqual(results,[False]*4+[True]*2)

from s2r_contactfit.vision import look,anchor,Observer,Pair
class Texture(unittest.TestCase):
    def test_front_camera(self):
        from s2r_contactfit.vision_run import source,frame
        pairs,_=source()
        for i in (4608,4645,4657):
            a,b=[frame(pairs[j][1])[0] for j in (i-1,i)]
            dx,n=look(a,b)
            self.assertIsNotNone(dx,i)
            self.assertTrue(n>=18 or n<=-6)
            self.assertTrue(30<dx<65)
    def test_identical(self):
        im=np.random.default_rng(0).integers(0,256,(360,640),np.uint8)
        self.assertIsNone(look(im,im)[0])
    def test_known_offset(self):
        im=np.random.default_rng(101).integers(0,256,(360,640),np.uint8)
        self.assertIsNone(look(im,np.roll(im,25,axis=1))[0])
        import cv2
        im=cv2.GaussianBlur(im,(9,9),1.)
        for dx in [-10,25]:
            v,n=look(im,np.roll(im,dx,axis=1))
            self.assertAlmostEqual(dx,v,places=1)
    def test_uniform(self):
        im=np.zeros((360,640),np.uint8)
        self.assertIsNone(look(im,im+30)[0])


class Monitor(unittest.TestCase):
    def setUp(self):
        self.dx=[2.,2.]
        self.obs=Observer([1.,1.],lambda a,b,prior=None:(self.dx[b],35))
        self.obs.push(self.pair(0))
        self.obs.push(self.pair(1))
        self.dx=[0.,0.]
    def pair(self,i,skew=0,delta=0):
        t=(i*100+delta)*MS
        return Pair(i,(t,t-skew),(t+MS,t+2*MS),(0,0),(0,1))
    def test_stop(self):
        rows=[self.obs.push(self.pair(i)) for i in range(2,8)]
        self.assertEqual([r['held'] for r in rows],[0,0,0,0,1,0])
    def test_disagree(self):
        self.dx=[2.,-2.]
        q=self.obs.push(self.pair(2))
        self.assertEqual((q['low'],q['consistent']),(0,0))
    def test_shift(self):
        self.assertEqual(self.obs.push(self.pair(2,10*MS))['state'],'observed')
        self.assertEqual(self.obs.push(self.pair(3,10*MS+1))['state'],'skew')
        self.assertEqual(self.obs.push(self.pair(4))['state'],'first')
    def test_reverse(self):
        self.dx=[-1.,-1.]
        r=self.obs.push(self.pair(2))
        self.assertEqual((r['origin'],r['heading'],r['trigger']),(0,1.,0))
    def test_gap(self):
        self.assertEqual(self.obs.push(self.pair(3))['state'],'gap')
        self.assertIsNone(self.obs.push(self.pair(4))['heading'])
    def test_timeout(self):
        self.assertFalse(self.obs.expire(252*MS))
        self.assertTrue(self.obs.expire(252*MS+1))
        self.assertEqual(self.obs.push(self.pair(3))['state'],'first')
    def test_missing(self):
        self.dx=[None,0.]
        self.assertEqual(self.obs.push(self.pair(2))['state'],'invalid')
    def test_bad_clock(self):
        self.assertEqual(self.obs.push(self.pair(2,delta=-100))['state'],'gap')
    def test_unknown_scale(self):
        with self.assertRaises(ValueError):Observer([np.nan,2.])
    def test_start_without_turn(self):
        obs=Observer([1.,1.],lambda a,b,prior=None:(0.,100))
        r=[obs.push(self.pair(i)) for i in range(10)]
        self.assertEqual(sum(x['held'] for x in r),0)
        self.assertEqual(r[-1]['low'],1)


class Correction(unittest.TestCase):
    def test_both_directions(self):
        for spin in [-1,1]:
            flag,v=anchor((3*spin,3*spin),361*spin,-1.)
            self.assertEqual((flag,v),('accepted',2*spin))
    def test_retain_previous(self):
        self.assertEqual(anchor((2.,None),361,-1.),('weak',-1.))
        self.assertEqual(anchor((3.,-2.),361,-1.),('inconsistent',-1.))
        self.assertEqual(anchor((10.,10.),361,-1.),('ambiguous',-1.))
    def test_slow_one_side(self):
        op=Low()
        for i in range(6):
            self.assertFalse(op.step([i*MS*100]*2,[(i+1)*MS*100]*2,[0.,.050001],True))
    def test_hold_resets(self):
        op=Low()
        results=[op.step([i*MS*100]*2,[(i+1)*MS*100]*2,[0.,0.],i!=3) for i in range(9)]
        self.assertEqual(results,[False]*8+[True])
