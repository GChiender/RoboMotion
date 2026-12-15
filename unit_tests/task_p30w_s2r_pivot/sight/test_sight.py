import unittest
import numpy as np
from s2r_pivot import sight_math as s
class Bounds(unittest.TestCase):
    def test_bracket(self):
        t=np.arange(-70,431,100)
        np.testing.assert_allclose(s.window(t,0,400),[.3,1,1,1,.7])

    def test_bilinear(self):
        t=np.arange(-70,431,100)
        links=s.edges(t,0,400,'endpoints')
        self.assertEqual(len(links),4)
        self.assertAlmostEqual(sum(w for i,j,w in links),1.)
        self.assertAlmostEqual(sum((t[j]-t[i])*w for i,j,w in links),400.)
        self.assertEqual(s.edges(t,30,330,'endpoints'),[(1,4,1.)])
    def test_missing_end(self):
        for t in [[-1,0,3],[1,3,6],[-1,0,0,5],[-1,3,np.nan]]:
            with self.assertRaises(ValueError):s.window(t,0,4)
    def test_compose(self):
        from scipy.spatial.transform import Rotation as R
        A=np.array([.07,.1,.2]);B=np.array([.12,0.,-.16])
        pair=s.aggregate([(A,.5),(B,1.)],'chain')
        np.testing.assert_allclose(R.from_rotvec(pair).as_matrix(),R.from_rotvec(A*.5).as_matrix()@R.from_rotvec(B).as_matrix())
        np.testing.assert_array_equal(s.aggregate([(A,.5),(B,.5)],'endpoints'),(A+B)/2.)
    def test_board_time(self):
        from scipy.spatial.transform import Rotation as R
        t=np.arange(4,dtype=np.int64)*20000000+1797000000000000000
        q=R.from_euler('z',[177,179,181,183],degrees=True).as_quat()
        rotations=s.orientations(t,q,np.array([t[0]+10000000,t[-1]-5000000]),20000000)
        self.assertAlmostEqual(np.degrees(s.attitude_diff(rotations,0,1)[2]),4.5)
        self.assertAlmostEqual(np.degrees(np.diff(s.yaw(rotations))[0]),4.5)
        with self.assertRaises(ValueError):s.orientations(t,q,t[1:-1],10000000)
        with self.assertRaises(ValueError):s.orientations(t,q*2,t[1:-1],20000000)
    def test_all_clocks(self):
        for shift in [-23,0,11,45]:
            t=np.arange(-130,571,100)+shift
            for method in ('chain','endpoints'):
                l=s.edges(t,0,400,method)
                self.assertTrue(all(0<w<=1 and i<j for i,j,w in l))
                self.assertAlmostEqual(sum((t[j]-t[i])*w for i,j,w in l),400.)
    def test_unsupported(self):
        with self.assertRaises(ValueError):s.edges([0,1,2],0,2,'other')
        with self.assertRaises(ValueError):s.aggregate([],'other')
    def test_original_no_image_gap(self):
        from s2r_pivot import sight_read as src
        k=src.anchors()
        self.assertEqual(k['D1L'],1797070558991494646)
        self.assertEqual(k['D2R'],1797070594881499455)
    def test_bad_tracks_missing(self):
        from s2r_pivot import sight_read as src
        cache={(0,1):(np.zeros((16,2)),np.zeros((16,2)),np.arange(16),0.)}
        frames=[dict(seq=0,unc=50,t=200000000),dict(seq=1,unc=50,t=300000000)]
        def status():
            z,row=src.optical({},'video0',frames,None,(0,1,1.),'chain','base',cache)
            self.assertIsNone(z)
            self.assertIsNone(row['z_deg'])
            return row['state']
        self.assertEqual(status(),'few')
        frames[1]['seq']=2
        self.assertEqual(status(),'frames')
        frames[1]['unc']=2000000
        self.assertEqual(status(),'clock')
    def test_interior(self):
        t=np.arange(-70,431,100)
        ls=s.edges(t,0,400,'chain')
        inside=[i for i,j,w in ls if t[i]>=0 and t[j]<=400]
        self.assertEqual(inside,[1,2,3])
        self.assertEqual(s.interior(t,0,400,ls),[(1,2,1.),(2,3,1.),(3,4,1.)])
        self.assertEqual(s.interior(t,0,400,s.edges(t,0,400,'endpoints')),[(1,4,1.)])
    def test_no_imu_used_for_estimation(self):
        from unittest.mock import patch
        from s2r_pivot import sight_read as src
        original=np.load
        accessed=[]
        class ReadOnly:
            def __init__(self,path):self.p=original(path)
            def __enter__(self):return self
            def __exit__(self,*args):self.p.close()
            def __getitem__(self,k):
                if k not in ('raw_target','raw_target_send_ns'):raise RuntimeError('forbidden '+k)
                accessed.append(k)
                return self.p[k]
        with patch.object(src.np,'load',ReadOnly),patch.object(src,'references',side_effect=AssertionError):
            f,e,g=src.extract()
        self.assertEqual(set(accessed),{'raw_target','raw_target_send_ns'})
        self.assertEqual([len(y) for y in (f,e,g)],[56,648,144])
        primary=[x for x,_,_ in g if x['method']=='chain' and x['scan']=='base']
        self.assertEqual(sum(x['status']=='ok' for x in primary),7)
        self.assertEqual({(x['event'],x['cam']) for x in primary if x['status']=='missing'},{('D2R','video0')})
        for row in primary:
            if row['status']=='ok':
                self.assertAlmostEqual(row['support_ms'],400.)
                self.assertEqual(row['optic']>0,row['event'].endswith('L'))
            else:self.assertIsNone(row['optic'])
