from unittest import TestCase
import numpy as np
from s2r_waitstation.edge import cover, sample

class Edge(TestCase):
    def test_physical_cover(self):
        rgb=np.full((54,96,3),125,np.uint8)
        x,m=cover(rgb,'black',12)
        self.assertEqual((m.shape,int(m.sum())),((54,96),648))
        self.assertTrue((x[:,:84]==125).all() and (x[:,84:]==0).all())
        self.assertTrue((rgb==125).all())

    def test_raw_clock(self):
        q=np.zeros((11,7));q[:,3]=1.;q[:,0]=np.arange(11,dtype=float)
        self.assertEqual(sample(q,100,0)[0],6)
        self.assertAlmostEqual(sample(q,100,1)[0],5.8)
    def test_invalid_clock(self):
        q=np.zeros((10,7));q[:,3]=1
        for m,c in [(10,0),(-100,0),(200,1),(100,3),(True,0)]:
            with self.assertRaises(ValueError):sample(q,m,c)
    def test_no_cover(self):
        x=np.full((54,96,3),90,np.uint8)
        y,m=cover(x,'open',12)
        self.assertFalse(m.any())
        np.testing.assert_array_equal(x,y)
    def test_material(self):
        x=np.full((54,96,3),90,np.uint8)
        for w in (6,9,10,11,12,13,14,18):
            y,m=cover(x,'stripe',w)
            self.assertEqual(m.sum(),54*w)
            self.assertEqual(len(np.unique(y[m])),2)
            self.assertEqual(y[27,-1,0],220)
            self.assertTrue((y[6,-1,:]==100).all())
    def test_unsupported(self):
        x=np.full((54,96,3),90,np.uint8)
        for w,k,data in [(0,'black',x),(96,'grey',x),(14,'abc',x),
                          (12,'black',x.astype(float)),(12,'black',x[:3])]:
            with self.assertRaises(ValueError):cover(data,k,w)
    def test_marker(self):
        from s2r_scenecam.edge_eval import diagnose
        x=np.zeros((54,96,3),np.uint8);x[:27]=100;x[27:]=170;x[21:31,-5:]=[214,48,30]
        self.assertEqual(diagnose(x)['vote'],1)
        for k in ('black','grey','stripe'):
            d=diagnose(cover(x,k,12)[0])
            self.assertEqual(d['vote'],2)
            if k=='stripe':self.assertEqual(d['offline'],0)
    def test_ramp(self):
        from s2r_waitstation.edge_guard import guard
        from PIL import Image
        x=np.zeros((54,96,3),np.uint8);x[:27]=100;x[27:]=170;x[21:31,-5:]=[214,48,30]
        z=cover(x,'ramp',12)[0]
        self.assertEqual(guard(Image.fromarray(z),0),2)
        self.assertEqual(guard(Image.fromarray(z[:,::-1]),0),2)
        self.assertEqual(guard(Image.fromarray(z),1),1)
        self.assertEqual(guard(Image.fromarray(x),0),0)
        self.assertEqual(guard(Image.fromarray(x),2),2)
        self.assertEqual(guard(None,0),2)
