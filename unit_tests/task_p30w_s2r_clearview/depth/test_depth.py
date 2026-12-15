import numpy as np
import unittest
from s2r_clearview.depth import world

class DepthTest(unittest.TestCase):
    def test_reproject(self):
        for deg in (0,50):
            a=np.deg2rad(deg)
            v=(np.arange(96)-47.5)[:,None]/32.
            depth=6-(1.7-v*np.sin(a))/np.cos(a)+np.zeros((96,160))
            z,f=world(depth,deg)
            np.testing.assert_allclose(z,1.7,atol=2e-6)
            np.testing.assert_allclose(f[:,0],((v-1.7*np.sin(a))/np.cos(a))[:,0],atol=2e-6)

from s2r_clearview.depth import HeightObserver

class ObserverTest(unittest.TestCase):
    def setUp(self):
        self.ref=np.full((96,160),6,np.float32)
        self.det=HeightObserver(self.ref,0)

    def image(self,x,height=1.7,y=48):
        im=self.ref.copy()
        im[y-4:y+4,x-4:x+4]-=height
        return im

    def test_inside(self):
        im=self.image(80)
        old=im.copy()
        self.assertEqual(self.det.sample(0,im)['warning'],1)
        np.testing.assert_array_equal(im,old)

    def test_approach(self):
        for times,expected in [((0,50,100,150),1),((0,50,150,200),0)]:
            det=HeightObserver(self.ref,0)
            votes=[det.sample(t,self.image(26+i))['warning'] for i,t in enumerate(times)]
            self.assertEqual(votes,[0,0,0,expected])

    def test_outside(self):
        for i,im in enumerate([self.ref,self.image(80,.55),self.image(80,y=65)]):
            self.assertEqual(self.det.sample(i*50,im)['warning'],0)

    def test_static(self):
        im=self.image(80)
        det=HeightObserver(im,0)
        self.assertEqual(det.sample(50,im)['warning'],0)

    def test_invalid(self):
        self.det.sample(0,self.ref)
        with self.assertRaises(ValueError):self.det.sample(0,self.ref)
        for v in (np.nan, np.inf,0.,-0.1):
            im=self.ref.copy()
            im[0,1]=v
            with self.assertRaises(ValueError):self.det.sample(50,im)
        with self.assertRaises(ValueError):HeightObserver(self.ref,80)

class GradeTest(unittest.TestCase):
    def test_height_measured_above_grade(self):
        ref=np.full((96,160),6,np.float32)
        raised=ref.copy()
        raised[44:52,96:104]-=.94
        flat=HeightObserver(ref,0)
        slope=HeightObserver(ref,0,(0.,np.tan(np.deg2rad(2.25))))
        self.assertEqual(flat.sample(50,raised)['warning'],0)
        self.assertEqual(slope.sample(50,raised)['warning'],1)

    def test_contradictory_surface_record(self):
        from unittest.mock import patch
        from s2r_clearview.depth_run import terrain
        import json
        data={'site':'U801','surface':'DW','meta':{'angle':0,'surface':'DW','origin':[16.4,0.,0.]}}
        with patch('pathlib.Path.read_text',return_value=json.dumps(data)):
            with self.assertRaisesRegex(ValueError,'DW'):
                terrain({'site':'U801','source':'a/b/trace.npz'})
