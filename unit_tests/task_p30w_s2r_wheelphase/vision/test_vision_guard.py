import unittest
from dataclasses import replace
import numpy as np
from s2r_wheelphase.vision_guard import Watch,Map,Health,Frame

class Supervisor(unittest.TestCase):
    def setUp(self):
        self.mask=np.ones((2,8),bool)
        self.g=Watch('job',1000,0,self.mask)

    def args(self,t=1020):
        return [t,Map('job',t,0,False),Health('job',t,True),
            Frame('job',t-20,t,np.full(self.mask.shape,3600,np.uint16))]

    def test_continuous(self):
        for t in range(1020,2020,20):self.assertEqual(self.g.step(*self.args(t)),'continue')
    def test_missing(self):
        for k,reason in [(1,'map'),(2,'health'),(3,'drop')]:
            g=Watch('job',1000,0,self.mask)
            args=self.args()
            args[k]=None
            self.assertEqual(g.step(*args),'stop')
            self.assertEqual(g.first_reason,reason)
    def test_obstacle(self):
        args=self.args()
        args[3].pixels[0,0]=2600
        self.assertEqual(self.g.step(*args),'stop')
        self.assertEqual(self.g.first_reason,'occupied')
    def test_unknown(self):
        args=self.args()
        args[3].pixels[0,0]=0
        self.assertEqual(self.g.step(*args),'stop')
        self.assertEqual(self.g.first_reason,'unknown')
    def test_no_revive(self):
        args=self.args()
        args[3]=None
        self.assertEqual(self.g.step(*args),'stop')
        for t in range(1040,2040,20):
            self.assertEqual(self.g.step(*self.args(t)),'hold')
            self.assertTrue(self.g.clear_now)
        self.assertEqual(self.g.first_ms,1020)
        self.assertEqual(self.g.first_reason,'drop')
    def test_clock_gap(self):
        self.assertEqual(self.g.step(*self.args(1040)),'stop')
    def test_repeated(self):
        self.g.step(*self.args(1020))
        with self.assertRaises(ValueError):self.g.step(*self.args(1020))
    def test_metadata(self):
        for i,changes in [(1,dict(rev=2)),(1,dict(rev=True)),(1,dict(stamp=1000)),(1,dict(scope='other')),
                          (1,dict(block=True)),(2,dict(valid=False)),(2,dict(stamp=1040)),
                          (3,dict(scope='old')),(3,dict(captured=980)),(3,dict(received=1021))]:
            g=Watch('job',1000,0,self.mask)
            args=self.args()
            args[i]=replace(args[i],**changes)
            self.assertEqual(g.step(*args),'stop')
    def test_future_pixels_not_read(self):
        class Poison:
            def __getattribute__(self,k):raise AssertionError(k)
        args=self.args()
        args[3]=replace(args[3],received=1021,pixels=Poison())
        self.assertEqual(self.g.step(*args),'stop')
        self.assertEqual(self.g.first_reason,'late')
    def test_map_reopens(self):
        args=self.args()
        args[1]=replace(args[1],rev=1,block=True)
        self.assertEqual(self.g.step(*args),'stop')
        args=self.args(1040)
        args[1]=replace(args[1],rev=2)
        self.assertEqual(self.g.step(*args),'hold')
        self.assertFalse(self.g.clear_now)
