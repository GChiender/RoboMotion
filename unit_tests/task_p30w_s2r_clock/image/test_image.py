import unittest
import numpy as np
from s2r_clock import image as im

class TestIntervals(unittest.TestCase):
    def test_partial_linear_and_sign(self):
        origin=1_797_070_500_000_000_000
        t=origin+np.arange(201,dtype=np.int64)*5_000_000
        arc=im.Gyro(t,np.linspace(0,2,201))
        a,b=origin+102_000_000,origin+299_000_000
        self.assertAlmostEqual(arc.integrate(a,b),.299**2-.102**2,places=11)
        self.assertGreater(arc.integrate(a+1000000,b+1000000),arc.integrate(a,b))
    def test_missing(self):
        with self.assertRaises(ValueError):im.Gyro([0,10_000_000],[1.,1.])
        x=im.Gyro([0,5_000_000],[1.,1.])
        with self.assertRaises(ValueError):x.integrate(-1,5000)
    def test_recovery(self):
        t=(np.arange(600)*5_000_000).astype(np.int64)
        g=im.Gyro(t,np.sin(t*4e-9))
        start=t[40:-80:20]
        for true in (-87,32):
            values=g.integrate(start+true*10**6,start+100*10**6+true*10**6)
            self.assertEqual(im.arg((im.predictions(g,start,start+100_000_000)-values)**2),true)
    def test_constant_unidentified(self):
        t=np.arange(500)*5_000_000
        g=im.Gyro(t,np.ones(len(t)))
        a=t[40:-80:20]
        self.assertIsNone(im.arg((im.predictions(g,a,a+100000000)-.1)**2))
    def test_partition_nearest(self):
        edges=[20,60,63,100]
        self.assertEqual(im.group(21,edges),'left_start')
        self.assertEqual(im.group(62,edges),'left_stop')
        self.assertEqual(im.group(63,edges),'right_start')
        self.assertEqual(im.group(91,edges),'right_body')
        self.assertEqual(im.group(1,edges),'outside')

class TestAlignment(unittest.TestCase):
    def test_holdout_is_fixed(self):
        from s2r_clock.image_run import assess
        true=im.GRID[:,None].astype(float)+np.zeros((len(im.GRID),3))
        out=assess(true,np.full(3,43.),13)
        self.assertEqual(out['locked_ms'],13)
        self.assertEqual(out['locked_rmse_deg'],30)
        self.assertEqual(out['profile_min_ms'],43)
        self.assertEqual(out['zero_rmse_deg'],43)
    def test_direct(self):
        from s2r_clock.image_run import direct
        x=np.arange(48,dtype=np.int64)*100000000
        sec=np.arange(48)/10.
        dx=np.diff(np.sin(sec*3.))
        edges=np.arange(47)
        mask=(edges>=3)&(edges<=42)
        self.assertEqual(direct(x-21*im.MS,dx,x,dx,mask)[0],21)
    def test_source_lock(self):
        from s2r_clock.image_run import seal,validate
        d={'fixed':19,'input':[1,2]}
        h=seal(d)
        validate(d,h)
        d['fixed']=18
        with self.assertRaises(ValueError):validate(d,h)
