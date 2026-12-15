import unittest
import numpy as np
from s2r_reentry.vision import position

class PathTest(unittest.TestCase):
    def test_continuity(self):
        for side in (-1,1):
            self.assertIsNone(position(side,-3649))
            for t,x in [(-3648,-3.),(-1649,-1.750625),(-1648,-1.75),(0,-.72),(1440,.72),(2540,.72),(3980,-.72)]:
                self.assertAlmostEqual(position(side,t),side*x)
            self.assertIsNone(position(side,1540))

from s2r_reentry.vision import WideEye

class EyeTest(unittest.TestCase):
    def setUp(self):
        self.base=np.full((96,256),6.,np.float32)
        self.eye=WideEye(self.base,0,(0.,0.))

    def packet(self,t,x):
        d=self.base.copy();d[44:52,x-4:x+4]-=.55
        return self.eye.sample(t,d)

    def test_approach(self):
        for x,k in [(32,1),(224,-1)]:
            self.setUp()
            seq=[self.packet(i*50,x+k*i) for i in range(4)]
            self.assertEqual([v['outer'] for v in seq],[0,0,0,1])
            self.assertEqual([v['inner'] for v in seq],[0]*4)

    def test_retreat(self):
        self.assertFalse(any(self.packet(i*50,32-i)['warning'] for i in range(8)))

    def test_drop(self):
        self.assertFalse(any(self.packet(t,32+i)['warning'] for i,t in enumerate((0,50,150,200))))

    def test_wall(self):
        self.assertIsNone(position(1,-1649,False))
        self.assertAlmostEqual(position(1,-1648,False),-1.75)

    def test_bad_measurements(self):
        d=self.base.copy()
        d[20,250]=np.nan
        for image in (d,self.base[:,:160],self.base.astype(np.uint16)):
            with self.assertRaises(ValueError):self.eye.sample(0,image)
        self.eye.sample(0,self.base)
        with self.assertRaises(ValueError):self.eye.sample(0,self.base)

    def test_no_immediate_edge_warning(self):
        out=[self.packet(i*50,31) for i in range(10)]
        self.assertEqual([v['warning'] for v in out],[0]*10)

    def test_center_only(self):
        d=self.base.copy()
        d[44:52,124:132]-=1.7
        v=self.eye.sample(0,d)
        self.assertEqual((v['inner'],v['outer'],v['warning']),(1,0,1))

    def test_slide(self):
        seq=[self.packet(i*50,32+i) for i in range(62)]
        self.assertTrue(any(v['outer'] and v['inner'] for v in seq))
        self.assertTrue(all(v['warning'] for v in seq[3:]))

from s2r_reentry.vision_score import path_plan,earliest

class TruthTest(unittest.TestCase):
    def test_boundary(self):
        center=np.array([2.,4.,0.]); axis=np.array([1.,0.,0.])
        scene=dict(size=[8,8],boxes=[])
        self.assertEqual([p[0] for p in path_plan(scene,center,axis,dict(target=True,side=1))],['wall'])
        self.assertEqual([p[0] for p in path_plan(scene,center,axis,dict(target=True,side=-1))],['old','extended'])
        scene['boxes']=[[4.4,3.5,4.5,4.5,1.]]
        self.assertEqual([p[0] for p in path_plan(scene,center,axis,dict(target=True,side=-1))],['wall'])

    def test_earlier_entry(self):
        c=dict(target=True,reference=4000,anchor=(0.,0.,0.),side=1,distance=1.4)
        q=np.zeros((18001,7))
        q[:,3]=1.
        q[:,1]=-2.8
        self.assertIsNone(earliest(q,c,False))
        self.assertEqual(earliest(q,c,True),352.)
        with self.assertRaises(ValueError):earliest(q[:7000],c,True)

class NearTest(unittest.TestCase):
    def test_region(self):
        from s2r_reentry.sensor import clip
        from s2r_reentry.vision import CENTER
        d=np.full((96,256),4.3,np.float32)
        ref=np.full_like(d,6.)
        narrow=clip(d,ref)
        self.assertEqual(narrow.shape,(96,160))
        np.testing.assert_array_equal(narrow[:,22:138],d[:,70:186])
        np.testing.assert_array_equal(narrow[:,:22],ref[:,48:70])
        np.testing.assert_array_equal(narrow[:,138:],ref[:,186:208])
