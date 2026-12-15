import unittest
import numpy as np
from s2r_passage import ground_math as g
class Tests(unittest.TestCase):
    def test_joint_transitions(self):
        m=np.zeros((6,16,7))
        m[[0,2,4],3::4,4]=3
        m[[1,3,5],3::4,4]=5
        m[1,3,1]=1
        m[3,7,4]=3
        self.assertEqual(g.edges(m).tolist(),[5])
    def test_exact_time(self):
        t=np.array([0,2,6,12])
        self.assertEqual(g.span(t,2,6,4).tolist(),[1,2])
        self.assertRaises(ValueError,g.span,t,2,7,4)
        self.assertRaises(ValueError,g.span,t,-1,2,4)
        self.assertRaises(ValueError,g.span,t,7,7,4)
    def test_circular(self):
        ang=np.deg2rad([178,179,-179,-178])*.5
        q=np.column_stack([np.zeros((4,2)),np.sin(ang),np.cos(ang)])
        self.assertAlmostEqual(g.rotation(np.array([0,2,4,6]),q,1,5),3)
        self.assertRaises(ValueError,g.rotation,np.array([0,2,4,6]),q,1,7)
    def test_returned_commands(self):
        t=np.arange(0,9,dtype=np.int64)*1_000_000
        u=np.zeros((9,3))
        u[4,1]=.01
        self.assertEqual(g.cause(t,u,t[2],t[5]),'command')
        self.assertEqual(g.cause(t,u,t[5],t[8]),'ok')
        self.assertEqual(g.cause(t,u,t[5],t[8]+1),'coverage')
    def test_trapezoid(self):
        t=np.array([0,2,5,8])*1_000_000
        w=np.array([0,2,5,8])
        self.assertAlmostEqual(g.angle(t,w,1_000_000,7_000_000),np.degrees(.024))
        self.assertRaises(ValueError,g.angle,t,w,2,9_000_000)
    def test_gap_exact_boundary(self):
        times=np.array([0,10_000_000,20_000_001],dtype=np.int64)
        self.assertEqual(g.angle(times,np.zeros(3),0,10_000_000),0)
        with self.assertRaisesRegex(ValueError,'gap'):
            g.angle(times,np.zeros(3),0,10_000_001)
    def test_correction_is_directional(self):
        from s2r_passage.ground_eyes import inverse
        p=np.array([[a,b] for a in range(80,580,40) for b in [70,190,290]],float)
        for cam in ['video0','video2']:
            z=inverse(p,p+[6.,0.],cam,[383.,0.,0.,0.,0.,0.,0.],100.)
            self.assertGreater(z[-1],0)
    def test_outage(self):
        from s2r_passage.ground_eyes import quality
        r=[dict(seq=1,unc=1000,t=0),dict(seq=2,unc=1_000_000,t=100_000_000)]
        self.assertEqual(quality(r),'ok')
        r[1]['seq']=3
        self.assertEqual(quality(r),'frames')
        r[1]['unc']+=1
        self.assertEqual(quality(r),'clock')
    def test_wheel_component(self):
        from s2r_passage.ground_motion import kinematic
        from s2r_passage.ground_raw import NAMES
        vals=np.arange(42,dtype=float)[None,:]
        ans=kinematic(dict(states=vals,order=NAMES),10)
        self.assertEqual(ans[0,0],10)
        self.assertEqual(ans[0,3],29)
        self.assertEqual(ans[0,15],41)
