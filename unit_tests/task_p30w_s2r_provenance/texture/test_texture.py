import unittest
import numpy as np
from s2r_provenance.texture import Check,rate,classify,similarity
MS=1_000_000
def frame(seed=42):
    y,x=np.indices((180,320))
    return ((np.sin((x+y+seed)*.5)+np.cos((2*x-y)*.17))*37+126).astype('uint8')
class Samples(unittest.TestCase):
    def setUp(self):
        self.im=frame()
        self.c=Check()
        self.c.step(0,120*MS,self.im,'old',None,120*MS)
    def observe(self,i=1,delta=0.,img=None,digest=None,age=120):
        return self.c.step(i*100*MS,(i*100+age)*MS,self.im if img is None else img,
                           str(i) if digest is None else digest,delta,age*MS)
    def test_packet(self):
        self.assertEqual(self.observe(digest='old')['cause'],'payload')
    def test_pixel(self):
        self.assertEqual(self.observe()['cause'],'pixels')
    def test_stationary(self):
        self.assertEqual(self.observe(img=self.im+1)['cause'],'none')
    def test_turn(self):
        for sign in (-1,1):
            self.setUp()
            im=self.im+1
            im[135:]=13
            self.assertEqual(self.observe(delta=sign,img=im)['cause'],'inconsistent')
    def test_weak(self):
        self.assertFalse(similarity(self.im*0,self.im*0)[0])
    def test_new(self):
        self.assertEqual(self.observe(delta=4.,img=np.roll(self.im,6,axis=1))['cause'],'none')
    def test_sum_low_speed(self):
        for k in range(1,5):
            r=self.observe(k,delta=.25,img=self.im+k)
            self.assertEqual(r['cause'],'inconsistent' if k==4 else 'none')
    def test_reset_on_moving_image(self):
        self.observe(delta=.8,img=self.im+1)
        r=self.observe(2,.3,np.roll(self.im,20,axis=1))
        self.assertEqual(r['cause'],'none')
    def test_missing(self):
        self.assertEqual(self.observe(delta=None)['status'],'imu_unknown')
        self.assertEqual(self.observe(2,delta=.8,img=self.im+1)['cause'],'none')
    def test_stale(self):
        self.assertEqual(self.observe(age=251)['status'],'old_image')
    def test_gap(self):
        self.assertEqual(self.observe(2,delta=3.)['status'],'frame_gap')
    def test_future(self):
        self.assertEqual(self.observe(0)['status'],'clock')
    def test_categories(self):
        self.assertEqual([classify(x) for x in [0.,-.02,.349,.35,None]],['still','slow','slow','turn','unknown'])
    def test_causal_integral(self):
        t=np.arange(0,120,5,dtype=np.int64)*MS
        g=np.ones_like(t,dtype=float)
        g[20:]=900
        h=t+10*MS
        self.assertAlmostEqual(rate(t,g,h,2*MS,100*MS,108*MS) or 0.,np.degrees(.098))
        self.assertIsNone(rate(t,g,h,2*MS,100*MS,90*MS))
    def test_board_gap(self):
        t=np.array([0,5,20,25,30])*MS
        self.assertIsNone(rate(t,np.ones(5),t,1,30*MS,40*MS))
    def test_host_gap(self):
        t=np.arange(6)*5*MS
        h=t.copy()
        h[3:]+=20*MS
        self.assertIsNone(rate(t,np.ones(6),h,1,25*MS,50*MS))
