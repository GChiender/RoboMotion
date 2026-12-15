"""Read archived traces independently of the analysis functions."""
from pathlib import Path
import csv
import hashlib
import json
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
D=HERE/'正式'
G=D/'几何'
OLD=HERE.parents[1]/'task_p30w_s2r_impact/axle/正式'
REVIEW=('D2L','D2R','CL3','CR2')

def rows(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()

class TestBank(unittest.TestCase):
    def test_archive(self):
        for file in (D/'计分.json',G/'几何.json'):
            for name,expected in json.loads(file.read_text())['files'].items():
                self.assertEqual(digest(file.parent/name),expected)
        self.assertEqual(len(rows(D,'板时')),14976)
        self.assertEqual(len(rows(D,'窗口')),32256)
        self.assertEqual(len(rows(D,'分轴归因')),3136)
        self.assertEqual(len(rows(G,'等效轮高')),96)
        self.assertEqual(len(rows(G,'轮高逐轴')),1824)

    def test_geometric_reference(self):
        with np.load(D/'D2L.npz')as bank,np.load(OLD/'review/D2L_given.npz')as ref,np.load(G/'D2L.npz')as geo:
            for m in ('m57','a54'):
                r=ref[m+'_given_dense']
                np.testing.assert_array_equal(bank[m+'_first'][:,:42],r[:41])
                np.testing.assert_array_equal(geo[m+'_given_0_dense'],r)
                for i in range(9):
                    t=40*(i+1)
                    np.testing.assert_array_equal(bank[m+'_dense'][i,0,0,:,:42],r[t:t+41])
                    np.testing.assert_array_equal(bank[m+'_normal'][i,0,0],ref[m+'_given_loads'][t:t+40,:,0])
                for sign in (1,-1):np.testing.assert_array_equal(geo[f'{m}_given_{sign}_tape'],bank['tape'])

    def test_support_sign(self):
        rows0=rows(G,'静态')
        self.assertEqual(len(rows0),52)
        names=sorted({r['pose']for r in rows0})
        self.assertEqual(names,['CL2_0','CL2_1','CR1_0','CR1_1','D1_0','D1_1'])
        matrix=np.array([[np.mean([float(r[k])for r in rows0 if r['pose']==name])for k in ('FL','FR','RL','RR')]for name in names])
        self.assertTrue((matrix*[1,-1,-1,1]>0).all())
        np.testing.assert_allclose(matrix.mean(axis=0),np.array(json.loads((G/'静态.json').read_text())['offset_m'])*1000)

    def test_factor_closure(self):
        for row in rows(D,'分轴归因'):
            actual=float(row['baseline'])**2-float(row['all_state'])**2
            self.assertAlmostEqual(actual,sum(float(row[k])for k in ('position','velocity','attitude_rate','wheel_speed')),11)

    def test_clock(self):
        points=rows(D,'板时')
        for row in points:
            t=int(row['ns']);l=int(row['boundary_ms'])*10**6
            self.assertLess(l,t)
            self.assertLessEqual(t-l,20_000_000)
        with np.load(D/'D2L.npz')as bank,np.load(OLD/'review/D2L_measured.npz') as real:
            frames=bank['a54_dense']
            for axis,col in [('RL',40),('RR',41),('wx',7),('wy',8),('wz',9)]:
                sub=[r for r in points if r['case']=='D2L' and r['axis']==axis and r['height']=='lowest' and r['model']=='a54']
                times=real['state_ns' if col>9 else 'imu_ns']
                np.testing.assert_array_equal(times[times>20_000_000],[int(r['ns'])for r in sub])
                for row in sub:
                    i=int(row['boundary_ms'])//20-1
                    t=int(row['ns'])%20_000_000 or 20_000_000
                    for mask in (0,3,7,8,15):
                        sm=np.interp(t,np.arange(41)*500_000,frames[i,0,mask,:,col])
                        self.assertAlmostEqual(float(row[f'm{mask:02d}']),sm,12)

    def test_peak_and_failure(self):
        rows0=[r for r in rows(D,'窗口') if r['case']=='D2L' and r['axis']=='RR' and r['band']=='b20' and r['model']=='a54']
        self.assertEqual(len(rows0),32)
        self.assertGreaterEqual(min(float(r['contact_ms'])for r in rows0 if r['contact_ms']),33.)
        for level in ('lowest','fixed'):
            rmse={int(a['mask']):float(a['rmse'])for a in rows0 if a['height']==level}
            self.assertGreater(rmse[15],rmse[0])
        with np.load(OLD/'review/D2L_measured.npz') as x,np.load(G/'D2L.npz')as z:
            for sign in (0,1,-1):
                p=next(r for r in rows(G,'等效轮高')if r['case']=='D2L' and r['given']=='0' and r['mode']=='a54' and int(r['sign'])==sign)
                src=z[f'a54_{sign}_dense']
                t=x['state_ns']
                pred=np.interp(t,np.arange(401)*500000,src[:,41])
                self.assertAlmostEqual(np.mean((pred-x['state'][:,15,1])**2)**.5,float(p['RR']))
                self.assertEqual(float(p['RR_contact_ms']),np.where(z[f'a54_{sign}_loads'][:,3,0]>1)[0][0]*.5)

    def test_no_cherry_picking(self):
        runs=rows(G,'等效轮高')
        for g,expected in [('review',4),('dev',4)]:
            result={}
            for sign in ('0','1','-1'):
                subset=[r for r in runs if r['mode']=='a54' and r['given']=='0' and r['group']==g and r['sign']==sign]
                self.assertEqual(len(subset),expected)
                result[sign]=np.mean([float(r['wheel'])for r in subset])
                if g=='review':
                    self.assertEqual({r['case'] for r in subset},set(REVIEW))
                    self.assertEqual(sum(float(r[ax])<=.15 for r in subset for ax in ('FL','FR','RL','RR')),{'0':8,'1':10,'-1':9}[sign])
                    self.assertEqual(sum(float(r[ax])<=.05 for r in subset for ax in ('wx','wy','wz')),2)
            self.assertEqual(result['1']<result['0'],g=='review')
