import unittest
import numpy as np
import s2r

class Contract(unittest.TestCase):
    def feature(self,name):
        self.assertTrue(callable(getattr(s2r,name,None)),name)
        return getattr(s2r,name)
    def test_c1_yaw(self):
        q=np.arange(0,1441,5)*np.pi/180
        quat=np.array([0*q,0*q,np.sin(q/2),np.cos(q/2)]).T
        np.testing.assert_allclose(self.feature('yaw')(quat),q,atol=1e-10)
        quat[2,1]=np.nan
        with self.assertRaises(ValueError):s2r.yaw(quat)
    def test_c1_reject_clock_gap(self):
        check=self.feature('clock')
        for t in ([0,500,500],[0,10000001],[0,-1],[3]):
            with self.assertRaises(ValueError):check(np.array(t),10)
        check(np.array([1,10000001]),10)
    def test_c2_causal(self):
        X=self.feature('history')
        a=np.zeros(100);a[30]=1;a[45]=-1
        m=X(a)
        self.assertEqual(m.shape,(100,60))
        self.assertEqual(np.count_nonzero(m[:30]),0)
        self.assertEqual(m[31,1],1)
        self.assertEqual(m[46,31],-1)
        self.assertFalse(m[75:].any())
    def test_c3_identification(self):
        fit=self.feature('fit')
        rng=np.random.default_rng(765)
        u=np.repeat(rng.choice([-1.,0,1.],120),8)
        g=np.exp(-((np.arange(30)-9)/4)**2);g*=1.25/g.sum()
        r=np.convolve(u,g)[:len(u)]
        est=fit(u,r,np.cumsum(r)*.02)
        self.assertTrue((est>=0).all())
        self.assertLess(np.mean((s2r.history(u)@est-r)**2)**.5,.01)
    def test_c4_policy(self):
        act=self.feature('act')
        for e in [-20,0,20]:
            self.assertLessEqual(abs(act(e,0,0,[1,.3,.1,.04])),1)
        self.assertEqual(act(0,0,0,[1,.3,.1,.04]),0)
    def test_c5_invalid(self):
        f=self.feature('vision_step')
        for r in [dict(valid=False),dict(valid=True,error_deg=None),dict(valid=True,error_deg=float('nan')),dict(valid=True,error_deg=75,confidence=0.)]:
            self.assertEqual(f(r,0,.5,[1,.3,.1,.04]),0)
        self.assertEqual(f(dict(valid=True,error_deg=80,confidence=1),0,0,[1,.3,.1,.04],age_s=.6),0)

    def test_c6_nonlinear(self):
        gain=self.feature("transform")
        z=gain(np.array([-1,-.18,-.13,0,.12,.18,1]),[.09,.08])
        np.testing.assert_allclose(z,[-1,-.08,0,0,0,.09,1])
        with self.assertRaises(ValueError):gain(np.array([1.01]),[.09,.08])
    def test_c7_bounded(self):
        shape=self.feature('drive_filter')
        a=shape(np.r_[np.zeros(10),np.ones(50),np.zeros(50)],1.3,.20)
        self.assertTrue(np.all(a[:10]==0) and 0<a[10]<1.3 and a.max()<=1.30001 and abs(a[-1])<1e-6)

    def test_c8_randomization(self):
        fn=self.feature('episodes')
        x=fn(301,24);y=fn(301,24);z=fn(302,24)
        self.assertTrue(np.array_equal(x,y))
        self.assertFalse(np.array_equal(x,z))
        self.assertTrue(np.any(x[0]<0) and np.any(x[0]>0))
    def test_c9_settling(self):
        self.assertTrue(self.feature("settled")(np.zeros(5),np.zeros(5)))
        self.assertFalse(s2r.settled(np.zeros(5),np.ones(5)))
        self.assertFalse(s2r.settled(np.r_[np.zeros(4),np.nan],np.zeros(5)))
        self.assertFalse(s2r.settled(np.zeros(4),np.zeros(4)))
    def test_c10_vectorized_convolution(self):
        from s2r.train import batch,BASE
        model=dict(positive=np.linspace(0,.085,30),negative=np.linspace(.09,0,30),anchors=[.07,.08])
        cases=np.array([[1.3,-1.5],[1,1],[0,2],[0,1],[0,0]])
        try: result=batch(model,[BASE],cases,trace=True)
        except IndexError: self.fail('full memory including delayed final tap is required')
        for j in range(2):
            u=s2r.transform(np.repeat(result['cmd'][:,0,j],5),model['anchors'])
            r=s2r.history(np.pad(u,(int(cases[2,j]),0))[:len(u)])@np.r_[model['positive'],model['negative']]
            np.testing.assert_allclose(result['rate'][:,0,j],r[4::5],atol=1e-11)
    def test_c11_observer(self):
        obs=self.feature('Observer')()
        def read(a):return dict(valid=True,confidence=.8,error_deg=a)
        self.assertIsNone(obs.update(read(10),read(40),.0))
        self.assertIsNone(obs.update(read(10),dict(valid=False),.0))
        self.assertAlmostEqual(abs(obs.update(read(179),read(-179),0)),180,places=6)
        self.assertAlmostEqual(obs.update(read(180),read(180),10.),170,places=6)
        self.assertIsNone(obs.update(read(100),read(98),0))
        self.assertIsNone(obs.update(read(float('nan')),read(1),0))
    def test_c12_same_lap(self):
        pair=self.feature('sync_views')
        row=lambda t:dict(observed_board_ns=t)
        a=[(-179,row(0)),(90,row(100_000_000)),(95,row(101_000_000))]
        b=[(179,row(10_000_000)),(-179,row(4_825_000_000)),(90,row(100_800_000))]
        matched=pair(a,b)
        self.assertEqual(len(matched),2)
        self.assertAlmostEqual(matched[0][0],-180.)
        self.assertEqual(matched[0][2],b[0][1])
        self.assertEqual(matched[1][1],a[2][1])
        self.assertEqual(pair(a,[]),[])
        self.assertEqual(pair(a[:1],[(10,row(10_000_001))]),[])
    def test_c13_subsample_excursion(self):
        check=self.feature('settled20')
        x=np.zeros(26);y=x.copy()
        y[0]=1
        self.assertTrue(check(x,y))
        y[1]=.051
        self.assertFalse(check(x,y))
        self.assertFalse(check(x[:24],x[:24]))
        self.assertFalse(check(x,np.full(26,np.nan)))
        x[-2]=.088
        self.assertFalse(check(x,np.zeros(26)))
    def test_c14_tilt(self):
        tilt=self.feature('tilt_error')
        q=np.array([[0,0,0,1],[0,0,1,0],[0,0,-1,0],[np.sin(.1),0,0,np.cos(.1)]])
        np.testing.assert_allclose(tilt(q,np.tile([0.,0.,0.,1.],(4,1))),[0,0,0,np.degrees(.2)],atol=1e-6)
        with self.assertRaises(ValueError):tilt(q,np.zeros_like(q))
