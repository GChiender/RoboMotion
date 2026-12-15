import unittest
from s2r_recheck.rgb_clocks import reasons, associate, matched
from s2r_rgb.inputs import MS

class Clock(unittest.TestCase):
    def test_limit(self):
        a=dict(batch=1,boot=0,board_ns=2*MS,imu_age_ns=10*MS,estimate_ns=100*MS,
               camera='video0',exact=True,host_ns=245*MS)
        b=dict(a,camera='video2',board_ns=12*MS)
        self.assertEqual(reasons([a,b],350*MS,250*MS),[])
        self.assertIn('age',reasons([a,b],350*MS+1,250*MS))
        for key,reason,bad in [('host_ns','incomplete',350*MS+1),('estimate_ns','clock',None),
                ('imu_age_ns','imu',10*MS+1),('imu_age_ns','imu',-1),('board_ns','sync',12*MS+1),
                ('boot','pair',1),('camera','pair','video0'),('exact','content',False)]:
            self.assertIn(reason,reasons([a,dict(b,**{key:bad})],350*MS,0))
        self.assertIn('gap',reasons([a,b],350*MS,250*MS+1))
    def test_invalid_pair(self):
        a=dict(boot=0,batch=1,camera='video0',board_ns=20*MS)
        b=dict(a,batch=2,camera='video2',board_ns=20*MS)
        self.assertFalse(matched(a,b))
    def test_no_future(self):
        result=associate([10,20,30],[15,32,34],25,31)
        self.assertEqual(result,0)
        self.assertEqual(associate([10,20,30],[15,32,34],25,12),-1)
