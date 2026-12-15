import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from s2r_prefix import vision_math as v

class Bearing(unittest.TestCase):
    def test_pure_rotation(self):
        a=np.eye(3)
        w=np.array([0.02, -0.01, 0.13])
        b=Rotation.from_rotvec(-w).apply(a)
        np.testing.assert_allclose(v.derotate(a,b,w),a,atol=1e-10)

    def test_horizontal(self):
        for direction in (-1.,1.):
            x,y=np.meshgrid(np.linspace(-.7,.7,8),np.linspace(-.38,.38,6))
            p=np.c_[np.full(48,direction),x.ravel(),y.ravel()]
            p/=np.linalg.norm(p,axis=1)[:,None]
            velocity=np.array([.17,-.03,.011])
            q=p-velocity*.1
            q/=np.linalg.norm(q,axis=1)[:,None]
            u,vertical,full=v.horizontal(p,q,np.arange(48),.1)
            np.testing.assert_allclose(u,velocity,atol=.0035)
            self.assertGreater(vertical,.004)
            self.assertLess(full,.0002)

    def test_vertical(self):
        p=np.random.default_rng(13).normal(size=(48,3))
        p/=np.linalg.norm(p,axis=1)[:,None]
        q=p-[0.,0.,.004]
        q/=np.linalg.norm(q,axis=1)[:,None]
        u,vertical,full=v.horizontal(p,q,np.arange(48),.1)
        np.testing.assert_allclose(u,[0.,0.,.04],atol=.0002)
        self.assertLess(vertical,.00002)

    def test_degenerate(self):
        x=np.full((48,3),1/np.sqrt(3.))
        with self.assertRaises(ValueError):v.horizontal(x,x,np.arange(48),.1)

    def test_clock(self):
        rows=[dict(begin=i*100,end=(i+1)*100,host=(i+1)*100+120) for i in range(6)]
        res=v.select(rows,450,450)
        self.assertIs(res['available'],rows[2])
        self.assertIs(res['previous'],rows[3])
        self.assertIs(res['across'],rows[4])
        self.assertIs(res['next'],rows[5])

    def test_integration(self):
        times=np.arange(0,115_000_000,5_000_000,dtype=np.int64)+1797070548480003265
        rates=np.outer(np.arange(len(times))/20.,[0.,0.,1.])
        w,g,i,j=v.integrate(times,rates,int(times[0])+123,int(times[0])+100000123)
        self.assertAlmostEqual(w[2],.050000123,places=10)
        self.assertEqual((g,i,j),(5_000_000,0,21))

    def test_gap(self):
        times=np.arange(0,140_000_000,10_000_000)
        with self.assertRaises(ValueError):
            v.integrate(times,np.zeros((len(times),3)),0,100_000_000)

    def test_late(self):
        a=dict(begin=100,end=200,host=301)
        b=dict(begin=200,end=300,host=302)
        selected=v.select([a,b],205,300)
        self.assertIsNone(selected['available'])
        self.assertIs(selected['previous'],a)
        self.assertIs(selected['across'],b)
        self.assertIsNone(selected['next'])
        with self.assertRaises(ValueError):v.select([a,a],200,400)

    def test_expansion(self):
        theta=.12
        R=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
        p=np.random.default_rng(42).uniform(0.,320.,(40,2))
        q=p@R*1.01+[20.,-3.]
        self.assertAlmostEqual(v.expansion(p,q,.1,'video2'),np.log(1.01)*10,places=8)
        self.assertAlmostEqual(v.expansion(p,q,.1,'video0'),-np.log(1.01)*10,places=8)
        self.assertIsNone(v.expansion(p*.1,q*.1,.1,'video0'))

    def test_wrong_view(self):
        p=np.ones((2,2))
        with self.assertRaises(ValueError):v.expansion(p,p,.1,'side')

    def test_reference_partition(self):
        from s2r_prefix.vision_readout import controls
        rows=[dict(event=e) for e in ['Q30','Q140','Q300','D1']]
        self.assertEqual(controls(rows,'Q30'),rows[:1])
        self.assertEqual(controls(rows,'Q'),rows[:3])
        self.assertEqual(controls(rows,'Q300'),rows[2:3])

class Archive(unittest.TestCase):
    def read(self,name):
        import csv
        from pathlib import Path
        with (Path(__file__).parent/'正式'/(name+'.csv')).open(encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))

    def test_late_excluded(self):
        events={r['event']:r for r in self.read('时点')}
        intervals=self.read('帧间')
        for s in self.read('窗口'):
            origin=events[s['event']]
            matching=[r for r in intervals if r['cam']==s['cam'] and r['event']==s['event'] and r['scan']=='raw11']
            received=[r for r in matching if int(r['host'])<=int(origin['bound_host_ns'])
                      and max(int(r[k]) for k in ('end','i1','joint1'))<=int(origin['anchor_ns'])]
            self.assertGreater(len(received),0)
            if s['stage']=='available':
                self.assertEqual(received[-1]['seq'],s['seq'])
            if s['stage'] in ('across','next'):
                self.assertEqual('0',s['eligible'])

    def test_control_population(self):
        controls=self.read('参考')
        for name in ('video0','video2'):
            rows=[r for r in self.read('帧间') if r['cam']==name and r['event'].startswith('Q')]
            self.assertEqual(len(rows),177)
            for item in controls:
                if item['cam']!=name:continue
                part=[r for r in rows if item['group'] in ('Q',r['event'])]
                self.assertEqual(len(part),int(item['accepted']))
                self.assertAlmostEqual(float(item['residual_px']),np.percentile([float(r['residual_px']) for r in part],95))

    def test_missing_not_zero(self):
        missing=[r for r in self.read('帧间') if r['state']!='ok']
        self.assertEqual({(r['seq'],r['cam']) for r in missing},{('5032','video0')})
        self.assertEqual(len(missing),5)
        for r in missing:self.assertEqual(r['optic_z'],'')
        changes=self.read('停后')
        self.assertEqual(sum(int(r['valid']) for r in changes),29)
        self.assertEqual(sum(int(r['total']) for r in changes),30)

    def test_same_pair_controls(self):
        rows=self.read('帧间')
        for cam in ('video0','video2'):
            selected=[r for r in rows if r['cam']==cam and r['event']=='D1' and r['seq']=='4569']
            self.assertEqual(len(selected),5)
            self.assertEqual(len({r['scale_rate'] for r in selected}),1)
            self.assertLess(float(selected[0]['scale_rate']),0)
            self.assertTrue(all(float(r['tx'])<0 for r in selected))
            self.assertTrue(all(float(r['gain_px'])>0 for r in selected))
