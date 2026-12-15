from unittest import TestCase
import numpy as np
from s2r_mapshift.proof import authorize
class Permission(TestCase):
    def setUp(self):
        self.c=np.zeros((20,8));self.s=np.zeros((20,12))
        self.c[:,0]=np.arange(20)*20;self.c[10:,1]=-1
        self.s[:,0]=self.c[:,0]+20
        self.c[:3,2]=[.02,.04,.02];self.c[:2,5]=.04
        self.e=[dict(ms=t,status=name,stopped=True,active='one',job='A',report=None,block=False,ok=False)
            for t,name in [(0,'ACCEPTED'),(200,'STEP_DONE')]]
    def test_ok(self):
        self.assertEqual(authorize(self.e,self.c,self.s),10)
    def test_early(self):
        self.e[0]['ms']=20
        with self.assertRaises(ValueError):authorize(self.e,self.c,self.s)
    def test_fault(self):
        self.s[0,6]=1
        with self.assertRaises(ValueError):authorize(self.e,self.c,self.s)
    def test_orphan(self):
        self.e[1]['active']='old'
        with self.assertRaises(ValueError):authorize(self.e,self.c,self.s)
    def test_station(self):
        self.e[1]['stopped']=False
        with self.assertRaises(ValueError):authorize(self.e,self.c,self.s)
    def test_resume(self):
        for i in range(2):self.e[i]['status']=('HOLD','RUNNING')[i]
        with self.assertRaises(ValueError):authorize(self.e,self.c,self.s)
    def test_ramp(self):
        self.c[1,2]=.07
        with self.assertRaises(ValueError):authorize(self.e,self.c,self.s)
