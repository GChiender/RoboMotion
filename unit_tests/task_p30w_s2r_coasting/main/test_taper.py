import math,unittest
from s2r_coasting import taper

class Limits(unittest.TestCase):
    def test_approach(self):
        for mode,v in [('fast',.12),('mid',.10),('slow',.08)]:
            for x,w in [(.20,0),(.18,0),(.12,.5),(.05,1)]:
                for h in (0,math.pi/2,-math.pi):
                    raw=[.15,-.02,.12]
                    actual=taper.apply(mode,[0,0],[x*math.cos(h),x*math.sin(h)],h,raw)
                    self.assertAlmostEqual(actual[0],.15+w*(v-.15))
                    self.assertEqual(actual[1:],raw[1:])
                    self.assertEqual(raw[0],.15)
    def test_no_motion(self):
        for cmd in ([0.,0.,0.],[0.,.03,.01],[.01,0.,.1],[-.15,0.,.12]):
            self.assertEqual(taper.apply('slow',[0.,0.],[.04,0.],0.,cmd),cmd)
        for along in [0.,-.1]:
            self.assertEqual(taper.apply('slow',[0,0],[along,.01],0.,[.15,0,0]),[.15,0,0])
    def test_bad_request(self):
        for key,h in [('mid',float('nan')),('run',0)]:
            with self.assertRaises(ValueError):taper.apply(key,[0,0],[.1,0],h,[.15,0,0])
