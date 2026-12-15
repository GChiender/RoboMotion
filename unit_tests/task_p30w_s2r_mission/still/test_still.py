import unittest
import numpy as np
from s2r_mission.still import extract,measure,signal,fit,MS

def image(seed=0):
    return np.random.RandomState(seed).randint(64,192,(720,1280),dtype=np.uint8)
class Still(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=image(0);cls.b=image(1)
        cls.x=extract(cls.a);cls.y=extract(cls.b)
    def test_S01_duplicate(self):
        self.assertEqual(measure(self.x,self.x)['flip'],0)
    def test_S02_dc(self):
        self.assertEqual(measure(self.x,extract(self.a+15))['flip'],0)
    def test_S03_noise(self):
        self.assertGreater(measure(self.x,self.y)['rate'],.2)
    def test_S04_partial(self):
        b=self.b.copy();b[:540]=self.a[:540]
        self.assertLess(measure(self.x,extract(b))['rate'],.17)
    def test_S05_blank(self):
        blank=extract(np.zeros_like(self.a))
        self.assertIsNone(measure(blank,blank)['rate'])
    def check(self,t=100,h=103,age=110,rate=.001):
        return signal(rate,.002,MS*t,MS*h,MS*age)
    def test_S06_clock(self):
        self.assertEqual(self.check(h=0),'clock')
        self.assertEqual(self.check(t=-2),'clock')
    def test_S07_expired(self):
        self.assertEqual(self.check(age=251),'old_image')
        self.assertEqual(self.check(age=-1),'old_image')
        self.assertEqual(self.check(age=250),'suspicious')
    def test_S08_gap(self):
        self.assertEqual(self.check(t=152),'gap')
    def test_S09_fit(self):
        self.assertAlmostEqual(fit([.004,None,.01]),.002)
        self.assertEqual(self.check(rate=.002),'none')
        self.assertEqual(self.check(rate=None),'sparse')
    def test_S10_shape(self):
        with self.assertRaises(ValueError):extract(self.a[:240])
        with self.assertRaises(ValueError):extract(self.a.astype(float))
    def test_S11_prefix(self):
        p=measure(self.x,self.x)
        measure(self.y,self.x)
        self.assertEqual(measure(self.x,self.x),p)
        self.assertEqual(self.check(rate=p['rate']),'suspicious')
