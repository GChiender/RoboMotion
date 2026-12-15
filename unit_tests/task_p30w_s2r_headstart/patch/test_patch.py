import unittest
import numpy as np
from s2r_headstart.patch import signals,windows,motion,classes,review

def clock():
    r=np.zeros((8,13));r[:,0]=np.arange(8)*60+4000
    r[:,1]=np.arange(8)+12;r[:,2]=r[:,0]-120
    return r

def noise():
    return np.random.default_rng(971).integers(0,256,size=(8,54,96,3),dtype=np.uint8)

class Pixels(unittest.TestCase):
    def test_exact(self):
        x=noise();x[:,:40]=x[0,:40]
        a=signals(x)
        self.assertTrue(np.all(a['local']==1))
        self.assertEqual(int(a['still'][0]),16*(40//3))
        self.assertTrue(np.all(a['recode']==0))

    def test_last_pixel(self):
        x=noise();x[:,-9:,-12:]=x[0,-9:,-12:]
        self.assertTrue(np.all(signals(x)['local']))
        x[3,-1,-1,0]^=1
        self.assertFalse(signals(x)['local'][0])

    def test_plain(self):
        x=noise();x[:,:40]=127
        self.assertFalse(np.any(signals(x)['local']))

    def test_constant(self):
        x=noise();x[:]=x[0]
        self.assertFalse(np.any(signals(x)['local']))
        self.assertFalse(np.any(signals(x)['recode']))

    def test_reencode_hint(self):
        x=np.full((4,54,96,3),120,dtype='u1')
        x[1,:,::2]=133;x[1,:,1::2]=107
        self.assertEqual(signals(x)['recode'][0],1)
        x[2]+=3
        self.assertEqual(signals(x)['recode'][0],0)

    def test_dc_limit(self):
        x=np.full((4,54,96,3),120,dtype='u1')
        x[1,:,::2]=130;x[1,:,1::2]=114
        self.assertEqual(signals(x)['recode'][0],1)
        x[1]+=1
        self.assertEqual(signals(x)['recode'][0],0)

    def test_luma_limit(self):
        x=noise();x[:,:9,:12]=128;x[:,0,0]=139
        self.assertFalse(signals(x)['local'][0])
        x[:,0,0]=140
        self.assertTrue(signals(x)['local'][0])

    def test_dimensions(self):
        with self.assertRaises(ValueError):signals(noise()[:3])
        with self.assertRaises(ValueError):signals(noise()[:,:40])
        with self.assertRaises(ValueError):signals(noise().astype(float))

class Decisions(unittest.TestCase):
    def test_windows(self):
        x=clock();self.assertEqual(windows(x),[3,4,5,6,7])

    def test_gap(self):
        for k,v in [(0,90),(0,-60),(1,1),(2,90),(2,-60)]:
            x=clock();x[4:,k]+=v
            self.assertEqual(windows(x),[3,7])

    def test_bound(self):
        x=clock();x[:,7]=1;x[-1,3]=.00420
        self.assertFalse(motion(x))
        x[-1,3]+=.00001
        self.assertTrue(motion(x))
        x[-1,7]=0
        self.assertFalse(motion(x))

    def test_classes(self):
        x=clock();self.assertEqual(classes(x),'still')
        x[:,7]=1;x[-1,5]=.03
        self.assertEqual(classes(x),'moving')
        x[1,7]=0;self.assertEqual(classes(x),'mixed')
        x[2,1]+=1;self.assertEqual(classes(x),'gap')

    def test_review(self):
        self.assertEqual(review(3,None,5),3)
        self.assertEqual(review(4,3,None),3)
        self.assertIsNone(review(None,None,None))

from s2r_headstart.patch_jpeg import signature,compatibility,packet
class JPEG(unittest.TestCase):
    def test_packets(self):
        x=noise()[0]
        blobs=[packet(x,q) for q in (61,68,74,79)]
        data=[signature(v) for v in blobs]
        self.assertEqual(compatibility(data),(True,0))
        self.assertEqual(compatibility([data[0]]*4),(False,0))

    def test_luma_change(self):
        data=[signature(packet(x,q)) for x,q in zip(noise(),(61,68,74,79))]
        valid,n=compatibility(data)
        self.assertFalse(valid)
        self.assertGreater(n,0)

    def test_chroma_change(self):
        a=np.zeros((54,96,3),'u1');a[:,:,0]=255
        b=np.zeros_like(a);b[:,:,1]=130
        valid,n=compatibility([signature(packet(x,q)) for x,q in zip([a,b,a,b],[95,94,95,94])])
        self.assertFalse(valid)
        self.assertGreater(n,0)

    def test_bad_jpeg(self):
        with self.assertRaises(ValueError):signature(b'bad')
        with self.assertRaises(ValueError):signature(packet(noise()[0],81)[:37])
        with self.assertRaises(ValueError):compatibility([])

    def test_mixed_sizes(self):
        a=signature(packet(noise()[0],80))
        b=signature(packet(noise()[0,:30],90))
        with self.assertRaises(ValueError):compatibility([a,b,a,b])

    def test_wide(self):
        x=np.tile(noise()[0],(13,13,1))
        valid,n=compatibility([signature(packet(x,q)) for q in (32,96,55,37)])
        self.assertTrue(valid)
        self.assertEqual(n,0)

from s2r_headstart.patch_case import region,balanced,diagnose,entries
from s2r_split.rear_faults import jpeg
class Case(unittest.TestCase):
    def test_region(self):
        x=noise()
        y=region(x,'upper')
        self.assertTrue(np.all(y[:,:40]==x[0,:40]))
        self.assertFalse(np.any(y[:,40:]!=x[:,40:]))
        self.assertTrue(np.any(y[1]!=x[1]))

    def test_center(self):
        x=noise()
        y=region(x,'center')
        self.assertTrue(np.all(y[:,20:33,36:60]==x[0,20:33,36:60]))
        self.assertTrue(np.array_equal(x[:,34:],y[:,34:]))

    def test_original(self):
        x=noise()
        im,raw=entries(x,'ordered',range(8))
        self.assertTrue(np.array_equal(im[1],jpeg(x[0],68)))
        self.assertEqual(len(raw),8)

    def test_negative(self):
        x=noise();q=list(range(60,68))
        im,raw=entries(x,'random_live',q)
        self.assertTrue(np.array_equal(im[3],jpeg(x[3],q[3])))
        self.assertEqual(len(raw),8)

    def test_balanced(self):
        labels={i:'still' if i<11 else 'moving' for i in range(31)}
        idx=balanced(labels)
        self.assertEqual(len(idx),16)
        self.assertEqual({0,10,11,30}.intersection(idx),{0,10,11,30})

    def test_still(self):
        x=noise();x[:,:40]=x[0,:40]
        out=diagnose(x,clock(),[])
        self.assertEqual(out['rgb'],3)
        self.assertIsNone(out['rgb_moving'])

    def test_moving(self):
        x=noise(); x[:,:40]=x[0,:40]
        r=clock(); r[:,7]=1;r[:,3]=np.arange(8)*.003
        out=diagnose(x,r,[])
        self.assertEqual(out['rgb_moving'],3)

    def test_dqt(self):
        x=noise()
        im,raw=entries(x,'ordered',range(60,68))
        out=diagnose(im,clock(),raw)
        self.assertEqual(out['packet'],3)

    def test_discontinuous(self):
        x=noise();x[:,:40]=x[0,:40]
        t=clock();t[2,1]=800
        self.assertEqual(diagnose(x,t,[])['rgb'],6)

from s2r_headstart.patch_confirm import invariant,intersect,strict
class Confirm(unittest.TestCase):
    def test_zone(self):
        x=noise();x[:,:40]=x[0,:40]
        self.assertTrue(invariant(x[:6])[0])
        x[5]=noise()[6]
        self.assertFalse(invariant(x[:6])[0])

    def test_global(self):
        x=noise();q=(61,68,74,79,83,87)
        a=[signature(packet(x[0],k)) for k in q]
        self.assertEqual(intersect(a)[:2],(True,False))

    def test_hybrid(self):
        x=noise();x[:,:40]=x[0,:40]
        a=[signature(packet(t,q)) for t,q in zip(x,(61,68,74,79,83,87))]
        self.assertEqual(intersect(a)[:2],(False,True))

    def test_uniform(self):
        a=signature(packet(noise()[0],94))
        self.assertEqual(intersect([a]*6)[:2],(False,False))

    def test_motion(self):
        x=noise(); x[:,:40]=x[0,:40]
        status=strict(x,clock(),[])
        self.assertEqual((status['cue'],status['flag']),(1,0))
        t=clock();t[:,7]=1;t[:,3]=np.arange(8)*.002
        self.assertEqual(strict(x,t,[])['flag'],1)

    def test_stream_gap(self):
        x=noise();x[:,:40]=x[0,:40]
        r=clock();r[3,1]+=2
        self.assertEqual(strict(x,r,[])['complete'],0)
